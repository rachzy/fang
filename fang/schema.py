"""Versioned strict feature schema."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .errors import ConfigError

DEFAULT_SCHEMA_RESOURCE = "schema.yaml"


@dataclass(frozen=True)
class FeatureSchema:
    """The set of columns a model may see, and the rules governing the rest."""

    schema_version: int
    target_column: str
    status_column: str
    label_mapping: dict[str, int]
    valid_statuses: tuple[str, ...]
    feature_columns: tuple[str, ...]
    excluded_columns: dict[str, tuple[str, ...]]
    required_columns: dict[str, tuple[str, ...]]
    unlabelled_values: tuple[str, ...] = ()
    mission_column: str | None = None
    missions: tuple[str, ...] = ()
    default_mission: str | None = None
    mission_prefixes: dict[str, str] = field(default_factory=dict)
    source: Path | None = field(default=None, compare=False)

    def compatible_with(self, installed: FeatureSchema) -> bool:
        """Allow metadata revisions only. Keep model inputs and interpretation fixed."""
        return replace(
            self,
            schema_version=installed.schema_version,
            excluded_columns=installed.excluded_columns,
        ) == installed

    def also_accepting(self, other: FeatureSchema) -> FeatureSchema:
        """This contract, also recognising the columns a compatible revision withholds.

        Files may be newer or older than the model reading them. Only withheld columns are
        added, so the model's inputs stay the same.
        """
        if not self.compatible_with(other):
            return self
        groups = {name: list(columns) for name, columns in self.excluded_columns.items()}
        known = set(self.known_columns)
        for name, columns in other.excluded_columns.items():
            groups.setdefault(name, []).extend(c for c in columns if c not in known)
        return replace(self, excluded_columns={n: tuple(c) for n, c in groups.items()})

    @property
    def known_columns(self) -> tuple[str, ...]:
        """Every column the contract recognises, in schema order."""
        seen: list[str] = list(self.feature_columns)
        for group in self.excluded_columns.values():
            seen.extend(c for c in group if c not in seen)
        return tuple(seen)

    @property
    def withheld_columns(self) -> tuple[str, ...]:
        """Columns that exist in the CSVs but must never reach a model."""
        return tuple(c for group in self.excluded_columns.values() for c in group)

    def required_for(self, mode: str) -> tuple[str, ...]:
        if mode not in self.required_columns:
            raise ConfigError(
                f"Unknown mode {mode!r}; expected one of {sorted(self.required_columns)}."
            )
        return self.required_columns[mode]

    def infer_mission(self, star_id: str) -> str | None:
        """Mission implied by a star id prefix (``TIC`` -> TESS), else the default."""
        for prefix, mission in self.mission_prefixes.items():
            if str(star_id).upper().startswith(prefix.upper()):
                return mission
        return self.default_mission

    def resolve_missions(
        self, frame: pd.DataFrame, star_ids: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """Each row's mission and any values outside ``missions``.

        The mission column wins where it is filled; empty cells and files
        without the column fall back to :meth:`infer_mission`.
        """
        inferred = np.array([self.infer_mission(s) for s in star_ids], dtype=object)
        if self.mission_column and self.mission_column in frame.columns:
            given = frame[self.mission_column]
            filled = given.notna() & given.astype(str).str.strip().ne("")
            values = np.where(
                filled.to_numpy(), given.astype(str).str.strip().str.upper().to_numpy(), inferred
            ).astype(object)
        else:
            values = inferred
        if not self.missions:
            return values, []
        invalid = sorted({str(v) for v in values if v not in self.missions})
        return values, invalid

    def positive_labels(self) -> tuple[str, ...]:
        return tuple(k for k, v in self.label_mapping.items() if v == 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_column": self.target_column,
            "status_column": self.status_column,
            "label_mapping": dict(self.label_mapping),
            "valid_statuses": list(self.valid_statuses),
            "feature_columns": list(self.feature_columns),
            "excluded_columns": {k: list(v) for k, v in self.excluded_columns.items()},
            "required_columns": {k: list(v) for k, v in self.required_columns.items()},
            "unlabelled_values": list(self.unlabelled_values),
            "missions": {
                "column": self.mission_column,
                "values": list(self.missions),
                "default": self.default_mission,
                "star_id_prefixes": dict(self.mission_prefixes),
            },
        }


def _read_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        text = (
            resources.files(f"{__package__}.resources")
            .joinpath(DEFAULT_SCHEMA_RESOURCE)
            .read_text(encoding="utf-8")
        )
    else:
        if not path.is_file():
            raise ConfigError(f"Schema file not found: {path}")
        text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigError("Schema file must contain a YAML mapping.")
    return data


def load_schema(path: str | Path | None = None) -> FeatureSchema:
    """Load the feature schema, defaulting to the packaged versioned copy."""
    resolved = Path(path) if path is not None else None
    return schema_from_mapping(_read_yaml(resolved), resolved)


def schema_from_mapping(data: dict[str, Any], resolved: Path | None = None) -> FeatureSchema:
    """Parse a training schema or the corresponding model sidecar."""
    version = data.get("schema_version")
    if type(version) is not int or not 1 <= version < 2**31:
        raise ConfigError("schema_version must be a positive int32.")

    missions = data.get("missions") or {}
    if not isinstance(missions, dict):
        raise ConfigError("Schema key 'missions' must be a mapping.")
    try:
        schema = FeatureSchema(
            schema_version=version,
            target_column=str(data["target_column"]),
            status_column=str(data["status_column"]),
            label_mapping={str(k): int(v) for k, v in data["label_mapping"].items()},
            valid_statuses=tuple(str(s) for s in data["valid_statuses"]),
            feature_columns=tuple(str(c) for c in data["feature_columns"]),
            excluded_columns={
                str(k): tuple(str(c) for c in v)
                for k, v in (data.get("excluded_columns") or {}).items()
            },
            required_columns={
                str(k): tuple(str(c) for c in (v or []))
                for k, v in (data.get("required_columns") or {}).items()
            },
            unlabelled_values=tuple(str(v) for v in (data.get("unlabelled_values") or [])),
            mission_column=(
                str(missions["column"]) if missions.get("column") is not None else None
            ),
            missions=tuple(str(v).upper() for v in (missions.get("values") or [])),
            default_mission=(
                str(missions["default"]).upper() if missions.get("default") is not None else None
            ),
            mission_prefixes={
                str(k): str(v).upper()
                for k, v in (missions.get("star_id_prefixes") or {}).items()
            },
            source=resolved,
        )
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"Invalid schema field: {exc}") from exc

    _check_schema_consistency(schema)
    return schema


def _check_schema_consistency(schema: FeatureSchema) -> None:
    features = set(schema.feature_columns)
    if len(features) != len(schema.feature_columns):
        dupes = sorted({c for c in schema.feature_columns if schema.feature_columns.count(c) > 1})
        raise ConfigError(f"Duplicate entries in feature_columns: {dupes}")

    overlap = features.intersection(schema.withheld_columns)
    if overlap:
        raise ConfigError(
            f"Columns appear in both feature_columns and excluded_columns: {sorted(overlap)}"
        )

    clash = set(schema.unlabelled_values).intersection(schema.label_mapping)
    if clash:
        raise ConfigError(
            f"Values appear in both label_mapping and unlabelled_values: {sorted(clash)}"
        )

    if set(schema.label_mapping.values()) != {0, 1}:
        raise ConfigError("label_mapping must map onto exactly the values {0, 1}.")

    known = set(schema.known_columns)
    for mode, required in schema.required_columns.items():
        missing = [c for c in required if c not in known]
        if missing:
            raise ConfigError(
                f"required_columns[{mode!r}] references unknown columns: {missing}"
            )

    if schema.mission_column is not None:
        if schema.mission_column in features:
            raise ConfigError(
                f"Mission column {schema.mission_column!r} must not be a feature; "
                "list it under excluded_columns."
            )
        if schema.mission_column not in schema.withheld_columns:
            raise ConfigError(
                f"Mission column {schema.mission_column!r} must be listed under "
                "excluded_columns so data files may carry it."
            )
    if schema.missions:
        named = [schema.default_mission, *schema.mission_prefixes.values()]
        unknown = sorted({m for m in named if m is not None and m not in schema.missions})
        if unknown:
            raise ConfigError(
                f"missions.default / star_id_prefixes name missions not in values: {unknown}"
            )
