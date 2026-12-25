"""Batch prediction into one consolidated, provenance-carrying CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import Dataset, load_dataset
from .errors import SchemaVersionError
from .schema import FeatureSchema, load_schema
from .stacking import STACK
from .training import POTENTIAL, UNLIKELY, ModelBundle, load_model

# `host_check` values. A flag is WHICH_STAR when a TOI on another star of the same TESS pixel has
# the same signal: the light curve cannot say which of the two dims. It stays a flag.
WHICH_STAR = "WHICH_STAR"
CLEAR = "CLEAR"
UNCHECKED = "UNCHECKED"
# Closer than this, two TIC IDs are one star (Shaula's SELF_MATCH_ARCSEC)
SAME_STAR_ARCSEC = 0.5

ADDED_COLUMNS = (
    "source_file",
    "star_id",
    "row_index",
    "prob_stack",
    "potential_probability",
    "decision_threshold",
    "prediction",
    "host_check",
    "model_name",
    "model_run_id",
)


def host_check(frame: pd.DataFrame) -> np.ndarray:
    """Whether each flag's signal is also listed on another star; None for other rows.

    Reads Shaula's twin columns and never changes a score or a flag. UNCHECKED when they are
    missing or blank. They describe only the nearest twin, so with several the flag is marked
    even when that one is the same star under a second TIC ID.
    """
    blank = pd.Series(np.nan, index=frame.index)
    twins = frame.get("n_twin_tois", blank).astype(float)
    same_star = frame.get("twin_sep_arcsec", blank).astype(float) < SAME_STAR_ARCSEC
    return np.select(
        [
            frame["prediction"] != POTENTIAL,
            twins.isna(),
            (twins > 1) | ((twins == 1) & ~same_star),
        ],
        [None, UNCHECKED, WHICH_STAR],
        default=CLEAR,
    )


def predict_dataset(
    model: str | Path | ModelBundle,
    data_dir: str | Path | None = None,
    output: str | Path | None = None,
    schema: FeatureSchema | None = None,
    dataset: Dataset | None = None,
) -> pd.DataFrame:
    """Score every candidate under ``data_dir`` with a saved model bundle.

    The returned frame keeps every original candidate column and appends the
    provenance, probability, and decision columns. Rows are ordered by source
    file then by their position within that file, so the output is stable
    across runs.
    """
    bundle = model if isinstance(model, ModelBundle) else load_model(model, schema=schema)

    if dataset is None:
        if data_dir is None:
            raise ValueError("Provide either data_dir or dataset.")
        accepted = schema or bundle.schema.also_accepting(load_schema())
        dataset = load_dataset(data_dir, mode="predict", schema=accepted)

    if dataset.schema.schema_version != bundle.schema.schema_version:
        raise SchemaVersionError(
            f"Data was validated against schema version {dataset.schema.schema_version} "
            f"but the model expects version {bundle.schema.schema_version}."
        )
    if tuple(dataset.feature_names) != tuple(bundle.feature_names):
        missing = [c for c in bundle.feature_names if c not in dataset.feature_names]
        extra = [c for c in dataset.feature_names if c not in bundle.feature_names]
        raise SchemaVersionError(
            "Feature columns do not match the trained model. "
            f"Missing: {missing or 'none'}; unexpected: {extra or 'none'}."
        )

    X = dataset.X
    # Every candidate is scored so the output stays auditable; only the
    # selected model's column feeds potential_probability and the decision.
    candidates = bundle.stack.all_probabilities(X)
    probabilities = candidates[bundle.selected_model]

    frame = dataset.frame.copy()
    for name in bundle.stack.base_learners:
        frame[f"prob_{name}"] = candidates[name]
    frame["prob_stack"] = candidates[STACK]
    frame["potential_probability"] = probabilities
    # Each row uses its mission's threshold where the model has one, else the pooled one.
    thresholds = np.broadcast_to(
        np.asarray(bundle.thresholds_for(dataset.mission), dtype=float), probabilities.shape
    )
    frame["decision_threshold"] = thresholds
    frame["prediction"] = np.where(probabilities >= thresholds, POTENTIAL, UNLIKELY)
    frame["host_check"] = host_check(frame)
    frame["model_name"] = bundle.selected_model
    frame["model_run_id"] = bundle.run_id

    frame = frame.sort_values(["source_file", "row_index"], kind="stable").reset_index(drop=True)

    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False)

    return frame


def prediction_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["prediction"].value_counts().to_dict()
    marks = frame["host_check"].value_counts().to_dict()
    return {
        "n_rows": len(frame),
        "n_stars": int(frame["star_id"].nunique()),
        POTENTIAL: int(counts.get(POTENTIAL, 0)),
        UNLIKELY: int(counts.get(UNLIKELY, 0)),
        WHICH_STAR: int(marks.get(WHICH_STAR, 0)),
        UNCHECKED: int(marks.get(UNCHECKED, 0)),
    }
