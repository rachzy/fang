"""Dataset discovery, validation, and the star-equal weighting scheme."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import DataValidationError, EmptyDatasetError
from .holdout import (
    SEEN_OVERLAPS_NAME,
    canonical_star,
    read_cross_ids,
    read_exclusions,
    read_seen_overlaps,
)
from .schema import FeatureSchema, load_schema

FILENAME_PATTERN = re.compile(r"^(?P<star_id>.+)_(?P<date>\d{8})$")

MODES = ("train", "predict")

PROVENANCE_COLUMNS = ("source_file", "star_id", "row_index")

# Shaula writes the star's KOI catalogue rows next to its candidates; they are
# reference data, not candidates.
CATALOGUE_SUFFIX = "-koi.csv"

# Augmented copies of a star's light curve, e.g. ``<star>_inverted_<date>.csv``.
# They share the star id so star-grouped folds never split a star from its copy.
AUGMENTED_VARIANTS = ("inverted",)


# ---------------------------------------------------------------------------
# Filenames
# ---------------------------------------------------------------------------
def parse_source_filename(filename: str) -> tuple[str, dt.date]:
    """Split ``<star-name>_<YYYYMMDD>.csv`` into its star id and date.

    Everything before the final underscore is the star id, so star names may
    themselves contain underscores. An augmented variant suffix such as
    ``_inverted`` is not part of the star id.
    """
    star_id, _, date = _parse_source_filename(filename)
    return star_id, date


def _split_variant(star_id: str) -> tuple[str, str | None]:
    for variant in AUGMENTED_VARIANTS:
        suffix = f"_{variant}"
        if star_id.endswith(suffix) and len(star_id) > len(suffix):
            return star_id[: -len(suffix)], variant
    return star_id, None


def _parse_source_filename(filename: str) -> tuple[str, str | None, dt.date]:
    name = Path(filename).name
    if not name.lower().endswith(".csv"):
        raise DataValidationError(
            f"{name!r}: expected a .csv file. Rename it to '<star-name>_<YYYYMMDD>.csv'."
        )
    stem = name[: -len(".csv")]
    match = FILENAME_PATTERN.match(stem)
    if match is None:
        raise DataValidationError(
            f"{name!r}: malformed filename. Expected '<star-name>_<YYYYMMDD>.csv', "
            "where the date is exactly 8 digits after the final underscore."
        )
    star_id = match.group("star_id")
    raw_date = match.group("date")
    if not star_id.strip():
        raise DataValidationError(f"{name!r}: star id is empty before the final underscore.")
    try:
        date = dt.datetime.strptime(raw_date, "%Y%m%d").date()
    except ValueError as exc:
        raise DataValidationError(
            f"{name!r}: {raw_date!r} is not a valid YYYYMMDD calendar date."
        ) from exc
    star_id, variant = _split_variant(star_id)
    return star_id, variant, date


def discover_files(data_dir: str | Path) -> list[Path]:
    """Return the candidate CSVs in ``data_dir``, sorted for deterministic order."""
    directory = Path(data_dir)
    if not directory.exists():
        raise EmptyDatasetError(
            f"Data directory not found: {directory}. Create it and add "
            "'<star-name>_<YYYYMMDD>.csv' files before running this command."
        )
    if not directory.is_dir():
        raise EmptyDatasetError(f"Not a directory: {directory}.")
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".csv"
        and not p.name.lower().endswith(CATALOGUE_SUFFIX)
    )
    if not files:
        raise EmptyDatasetError(
            f"No candidate CSV files found in {directory}. Add at least one "
            "'<star-name>_<YYYYMMDD>.csv' file, then re-run this command."
        )
    return files


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def star_balanced_weights(star_ids: np.ndarray | pd.Series) -> np.ndarray:
    """Weights giving every star the same total, with a mean weight of 1.

    Recomputed for each fitting subset so the property holds for that fit,
    since stars can contribute different numbers of rows to different fits.
    """
    ids = np.asarray(star_ids)
    if ids.size == 0:
        return np.zeros(0, dtype=float)

    unique, inverse = np.unique(ids, return_inverse=True)
    counts = np.bincount(inverse)
    weights = 1.0 / counts[inverse]
    return weights * (ids.size / float(len(unique)))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    """A validated collection of candidate rows drawn from per-star CSVs."""

    mode: str
    schema: FeatureSchema
    frame: pd.DataFrame
    features: pd.DataFrame
    star_id: np.ndarray
    source_file: np.ndarray
    row_index: np.ndarray
    weights: np.ndarray
    files: tuple[Path, ...]
    file_checksums: dict[str, str]
    y: np.ndarray | None = None
    status: np.ndarray | None = None
    n_unlabelled: int = 0
    n_files_without_candidates: int = 0
    mission: np.ndarray | None = None
    # Physical-star key per row: folds and star weights group on it. Equal to star_id unless a
    # cross-ID table joins a star's KIC and TIC files.
    group_id: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.group_id is None:
            self.group_id = np.asarray(self.star_id, dtype=object).copy()
        if self.mission is None:
            self.mission = np.array(
                [self.schema.infer_mission(s) for s in self.star_id], dtype=object
            )

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.features.columns)

    @property
    def stars(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.star_id.tolist())))

    @property
    def X(self) -> np.ndarray:
        return self.features.to_numpy(dtype=float, copy=True)

    def require_supervision(self) -> np.ndarray:
        """Return the label array, raising if the dataset is unlabelled."""
        if self.y is None:
            raise DataValidationError(
                "This dataset has no labels. Load it with mode='train' from a "
                "directory whose files carry candidate_label and detection_status."
            )
        return self.y

    def summary(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "mode": self.mode,
            "schema_version": self.schema.schema_version,
            "n_rows": len(self.frame),
            "n_stars": len(self.stars),
            "n_files": len(self.files),
            "n_features": len(self.features.columns),
            "n_files_without_candidates": self.n_files_without_candidates,
            "n_unlabelled": self.n_unlabelled,
            "stars": list(self.stars),
            "mission_counts": {
                str(k): int(v)
                for k, v in pd.Series(self.mission).value_counts().sort_index().items()
            },
        }
        if self.y is not None:
            info["n_positive"] = int(self.y.sum())
            info["n_negative"] = int((self.y == 0).sum())
            if self.status is not None:
                info["status_counts"] = {
                    str(k): int(v)
                    for k, v in pd.Series(self.status).value_counts().sort_index().items()
                }
        return info


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(errors: list[str]) -> None:
    if errors:
        bullet = "\n  - ".join(errors)
        raise DataValidationError(f"Dataset failed validation:\n  - {bullet}")


def load_dataset(
    data_dir: str | Path,
    mode: str = "train",
    schema: FeatureSchema | None = None,
    holdout_manifest: Path | None = None,
    cross_ids: Path | None = None,
) -> Dataset:
    """Read, validate, and assemble every candidate CSV under ``data_dir``.

    With ``cross_ids`` (Shaula's ``data/stars/cross_ids.csv``) rows are grouped by physical star,
    and a training star that is another ID of a holdout star is refused unless the pair is in
    ``holdout_seen_overlaps.csv`` next to the holdout manifest.
    """
    if mode not in MODES:
        raise DataValidationError(f"Unknown mode {mode!r}; expected one of {list(MODES)}.")
    schema = schema or load_schema()

    exclusions = (
        read_exclusions(holdout_manifest)
        if mode == "train" and holdout_manifest is not None else None
    )
    aliases = read_cross_ids(Path(cross_ids)) if cross_ids is not None else None
    held_by_key: dict[str, set[str]] = {}
    approved: set[tuple[str, str]] = set()
    if exclusions is not None and aliases is not None:
        for held in exclusions:
            held_by_key.setdefault(aliases.key(held), set()).add(held)
        overlaps = Path(holdout_manifest).with_name(SEEN_OVERLAPS_NAME)
        if overlaps.exists():
            approved = read_seen_overlaps(overlaps)
    files = discover_files(data_dir)
    errors: list[str] = []

    # -- filenames and one-file-per-star-and-variant -------------------------
    stars_by_file: dict[Path, str] = {}
    seen: dict[tuple[str, str | None], Path] = {}
    for path in files:
        try:
            star_id, variant, _ = _parse_source_filename(path.name)
        except DataValidationError as exc:
            errors.append(str(exc))
            continue
        if exclusions is not None:
            star_id = canonical_star(star_id)
            if star_id in exclusions:
                raise DataValidationError(f"Holdout overlap in {path.name}")
            if aliases is not None:
                same = held_by_key.get(aliases.key(star_id), set())
                unapproved = sorted(h for h in same if (h, star_id) not in approved)
                if unapproved:
                    raise DataValidationError(
                        f"Holdout overlap in {path.name}: same physical star as {unapproved}"
                    )
        key = (star_id, variant)
        if key in seen:
            kind = f"{variant} " if variant else ""
            errors.append(
                f"Star {star_id!r} appears in multiple {kind}files ({seen[key].name} and "
                f"{path.name}). Keep exactly one file per star (plus one per augmented "
                "variant) in a dataset."
            )
            continue
        seen[key] = path
        stars_by_file[path] = star_id
    _fail(errors)

    # -- per-file reads and column checks -----------------------------------
    known = set(schema.known_columns)
    required = set(schema.required_for(mode))
    frames: list[pd.DataFrame] = []
    n_without_candidates = 0

    for path in files:
        star_id = stars_by_file[path]
        try:
            raw = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            raw = pd.DataFrame()
        except Exception as exc:  # pragma: no cover - pandas surfaces many types
            errors.append(f"{path.name}: could not be parsed as CSV ({exc}).")
            continue

        if exclusions is not None and "mission" in raw:
            for mission in raw["mission"].dropna().unique():
                if str(mission).strip():
                    canonical_star(star_id, str(mission))

        # Shaula writes a blank or header-only file when a star has no candidates.
        if raw.empty:
            n_without_candidates += 1
            continue

        unknown = [c for c in raw.columns if c not in known]
        if unknown:
            errors.append(
                f"{path.name}: unknown columns {sorted(unknown)}. Update the feature schema "
                f"(currently version {schema.schema_version}) before ingesting them."
            )

        missing_features = [c for c in schema.feature_columns if c not in raw.columns]
        if missing_features:
            errors.append(f"{path.name}: missing required feature columns {missing_features}.")

        missing_required = [c for c in sorted(required) if c not in raw.columns]
        if missing_required:
            errors.append(
                f"{path.name}: missing columns required for mode {mode!r}: {missing_required}."
            )

        duplicated = raw.duplicated(keep=False)
        if bool(duplicated.any()):
            rows = (np.flatnonzero(duplicated.to_numpy()) + 2).tolist()
            errors.append(
                f"{path.name}: duplicate candidate rows at CSV lines {rows}. "
                "Remove repeated candidates before ingesting."
            )

        block = raw.copy()
        block.insert(0, "source_file", path.name)
        block.insert(1, "star_id", star_id)
        block.insert(2, "row_index", np.arange(len(raw), dtype=int))
        frames.append(block)

    _fail(errors)
    if not frames:
        raise EmptyDatasetError(
            f"Every file in {data_dir} has no candidate rows. Add at least one "
            "star with detected candidates, then re-run this command."
        )
    frame = pd.concat(frames, ignore_index=True)

    # Rows without a catalogue verdict cannot supervise a model.
    n_unlabelled = 0
    if schema.target_column in frame.columns:
        unlabelled = frame[schema.target_column].isin(list(schema.unlabelled_values))
        n_unlabelled = int(unlabelled.sum())
        if mode == "train" and n_unlabelled:
            frame = frame.loc[~unlabelled].reset_index(drop=True)
            if frame.empty:
                raise EmptyDatasetError(
                    f"Every candidate in {data_dir} is unlabelled "
                    f"({sorted(schema.unlabelled_values)}); nothing to train on."
                )

    # -- feature dtypes, infinities, empty features -------------------------
    features = frame.loc[:, list(schema.feature_columns)].copy()
    for column in features.columns:
        coerced = pd.to_numeric(features[column], errors="coerce")
        bad = coerced.isna() & features[column].notna()
        if bool(bad.any()):
            offenders = sorted({str(v) for v in features.loc[bad, column].unique()})[:5]
            errors.append(
                f"Feature {column!r} contains non-numeric values (e.g. {offenders}). "
                "Feature columns must be numeric; NaN is permitted for missing values."
            )
        features[column] = coerced.astype(float)

    infinite = features.columns[np.isinf(features.to_numpy(dtype=float, na_value=np.nan)).any(0)]
    if len(infinite):
        errors.append(
            f"Infinite values in features {sorted(infinite)}. Replace them with NaN "
            "upstream; NaN is imputed inside the model folds, infinities are not accepted."
        )

    # Only training needs observed values; a lone star at prediction time may lack a feature.
    empty = (
        [c for c in features.columns if bool(features[c].isna().all())]
        if mode == "train"
        else []
    )
    if empty:
        errors.append(
            f"Features {empty} are entirely empty across the dataset. Populate them or "
            "remove them from the schema before training."
        )

    # -- supervision --------------------------------------------------------
    y: np.ndarray | None = None
    status: np.ndarray | None = None

    has_label = schema.target_column in frame.columns
    has_status = schema.status_column in frame.columns
    if mode == "train" or (has_label and has_status):
        if has_label:
            labels = frame[schema.target_column]
            accepted = list(schema.label_mapping) + list(schema.unlabelled_values)
            invalid = sorted({str(v) for v in labels[~labels.isin(accepted)].unique()})
            if invalid:
                errors.append(
                    f"Invalid {schema.target_column} values {invalid}. Expected one of "
                    f"{sorted(accepted)}."
                )
            elif not n_unlabelled or mode == "train":
                y = labels.map(schema.label_mapping).to_numpy(dtype=int)
        if has_status:
            statuses = frame[schema.status_column]
            invalid = sorted(
                {str(v) for v in statuses[~statuses.isin(list(schema.valid_statuses))].unique()}
            )
            if invalid:
                errors.append(
                    f"Invalid {schema.status_column} values {invalid}. Expected one of "
                    f"{sorted(schema.valid_statuses)}."
                )
            else:
                status = statuses.to_numpy(dtype=object)

    _fail(errors)

    if mode == "train":
        assert y is not None  # guaranteed by the checks above
        if len(np.unique(y)) < 2:
            errors.append(
                f"Training data contains only one class of {schema.target_column}. "
                "Add stars covering both CONFIRMED and FALSE-POSITIVE candidates."
            )
        _fail(errors)

    star_id = frame["star_id"].to_numpy(dtype=object)
    group_id = (
        np.array([aliases.key(s) for s in star_id], dtype=object)
        if aliases is not None else star_id.copy()
    )
    mission, invalid_missions = schema.resolve_missions(frame, star_id)
    if invalid_missions:
        errors.append(
            f"Unknown mission values {invalid_missions}; expected one of "
            f"{list(schema.missions)}."
        )
    _fail(errors)

    return Dataset(
        mode=mode,
        schema=schema,
        frame=frame,
        features=features,
        star_id=star_id,
        source_file=frame["source_file"].to_numpy(dtype=object),
        row_index=frame["row_index"].to_numpy(dtype=int),
        weights=star_balanced_weights(group_id),
        files=tuple(files),
        file_checksums={p.name: _checksum(p) for p in files},
        y=y,
        status=status,
        n_unlabelled=n_unlabelled,
        n_files_without_candidates=n_without_candidates,
        mission=mission,
        group_id=group_id,
    )


def validate_dataset(
    data_dir: str | Path,
    mode: str = "train",
    schema: FeatureSchema | None = None,
    holdout_manifest: Path | None = None,
    cross_ids: Path | None = None,
) -> dict[str, Any]:
    """Validate ``data_dir`` and return a summary; raises on any violation."""
    return load_dataset(
        data_dir, mode=mode, schema=schema, holdout_manifest=holdout_manifest,
        cross_ids=cross_ids,
    ).summary()
