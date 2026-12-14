"""Per-mission handling: mission resolution, thresholds, predictions and reports."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from fang.config import Config
from fang.data import load_dataset
from fang.errors import DataValidationError
from fang.evaluate import evaluate_dataset
from fang.predict import predict_dataset
from fang.stacking import STACK, fit_stack, row_thresholds
from fang.tests.conftest import write_synthetic_dataset
from fang.training import train_model


def _mission_config(fast_config: Config, minimum: int) -> Config:
    data = copy.deepcopy(fast_config.to_dict())
    data["objective"]["mission_min_positives"] = minimum
    return Config(data=data)


def _split_missions(directory, tess_every: int = 2):
    """Mark every ``tess_every``-th star file as TESS through the mission column."""
    for index, path in enumerate(sorted(directory.glob("*.csv"))):
        if index % tess_every == 0:
            frame = pd.read_csv(path)
            frame["mission"] = "tess"
            frame.to_csv(path, index=False)
    return directory


@pytest.fixture(scope="module")
def mixed_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("mixed-missions")
    return _split_missions(write_synthetic_dataset(directory, n_stars=12, seed=7))


@pytest.fixture(scope="module")
def mixed(mixed_dir, schema):
    return load_dataset(mixed_dir, mode="train", schema=schema)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
def test_mission_column_is_read_and_upper_cased(mixed):
    assert set(mixed.mission) == {"KEPLER", "TESS"}
    assert mixed.summary()["mission_counts"]["TESS"] > 0


def test_mission_falls_back_to_the_star_id_prefix(tmp_path, schema):
    write_synthetic_dataset(tmp_path, n_stars=4, seed=3)
    for path in sorted(tmp_path.glob("*.csv"))[:2]:
        frame = pd.read_csv(path).drop(columns=["mission"])
        path.unlink()
        frame.to_csv(tmp_path / path.name.replace("Synth-", "TIC9"), index=False)
    dataset = load_dataset(tmp_path, mode="train", schema=schema)
    by_star = dict(zip(dataset.star_id, dataset.mission, strict=True))
    assert {m for s, m in by_star.items() if s.startswith("TIC")} == {"TESS"}
    assert {m for s, m in by_star.items() if not s.startswith("TIC")} == {"KEPLER"}


def test_an_empty_mission_cell_falls_back_to_the_prefix(tmp_path, schema):
    write_synthetic_dataset(tmp_path, n_stars=4, seed=3)
    path = sorted(tmp_path.glob("*.csv"))[0]
    frame = pd.read_csv(path)
    frame["mission"] = np.nan
    frame.to_csv(path, index=False)
    dataset = load_dataset(tmp_path, mode="train", schema=schema)
    assert set(dataset.mission) == {"KEPLER"}


def test_unknown_mission_is_rejected(tmp_path, schema):
    write_synthetic_dataset(tmp_path, n_stars=4, seed=3)
    path = sorted(tmp_path.glob("*.csv"))[0]
    frame = pd.read_csv(path)
    frame["mission"] = "K2"
    frame.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="Unknown mission values"):
        load_dataset(tmp_path, mode="train", schema=schema)


def test_relabel_columns_are_accepted_and_withheld(tmp_path, schema):
    write_synthetic_dataset(tmp_path, n_stars=4, seed=3)
    path = sorted(tmp_path.glob("*.csv"))[0]
    frame = pd.read_csv(path)
    frame["candidate_label_original"] = ["FALSE-POSITIVE"] + [None] * (len(frame) - 1)
    frame["relabel_reason"] = ["viable"] + [None] * (len(frame) - 1)
    frame.to_csv(path, index=False)
    dataset = load_dataset(tmp_path, mode="train", schema=schema)
    assert "relabel_reason" not in dataset.features.columns


def test_fp_subtype_columns_are_accepted_and_withheld(tmp_path, schema):
    write_synthetic_dataset(tmp_path, n_stars=4, seed=3)
    path = sorted(tmp_path.glob("*.csv"))[0]
    frame = pd.read_csv(path)
    frame["fp_subtype"] = ["EB"] + [None] * (len(frame) - 1)
    frame["fp_subtype_strength"] = ["strong"] + [None] * (len(frame) - 1)
    frame.to_csv(path, index=False)
    dataset = load_dataset(tmp_path, mode="train", schema=schema)
    assert "fp_subtype" not in dataset.features.columns
    assert "fp_subtype_strength" not in dataset.features.columns


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
def test_row_thresholds_fall_back_to_the_pooled_value():
    values = row_thresholds(0.4, {"TESS": 0.7}, np.array(["TESS", "KEPLER", "TESS"]))
    assert values.tolist() == [0.7, 0.4, 0.7]
    assert row_thresholds(0.4, {"TESS": 0.7}, None) == 0.4


def test_missions_with_enough_positives_get_their_own_threshold(mixed, fast_config):
    config = _mission_config(fast_config, minimum=3)
    y = mixed.require_supervision()
    result = fit_stack(
        mixed.X, y, mixed.star_id, config, mixed.feature_names, missions=mixed.mission
    )
    assert set(result.mission_thresholds) == {STACK, *config.base_learners}
    for by_mission in result.mission_thresholds.values():
        assert set(by_mission) == {"KEPLER", "TESS"}
    per_row = result.thresholds_for(mixed.mission, STACK)
    tess = mixed.mission == "TESS"
    assert np.allclose(per_row[tess], result.stack.mission_thresholds[STACK]["TESS"])
    assert np.allclose(per_row[~tess], result.stack.mission_thresholds[STACK]["KEPLER"])


def test_thin_missions_keep_the_pooled_threshold(mixed, fast_config):
    config = _mission_config(fast_config, minimum=10_000)
    y = mixed.require_supervision()
    result = fit_stack(
        mixed.X, y, mixed.star_id, config, mixed.feature_names, missions=mixed.mission
    )
    assert result.mission_thresholds == {}
    assert np.allclose(result.thresholds_for(mixed.mission), result.threshold)


def test_zero_minimum_disables_mission_thresholds(mixed, fast_config):
    config = _mission_config(fast_config, minimum=0)
    y = mixed.require_supervision()
    result = fit_stack(
        mixed.X, y, mixed.star_id, config, mixed.feature_names, missions=mixed.mission
    )
    assert result.stack.mission_thresholds == {}


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained_mixed(mixed, fast_config):
    return train_model(
        dataset=mixed, config=_mission_config(fast_config, minimum=3), run_evaluation=False
    )


def test_predictions_use_each_rows_mission_threshold(trained_mixed, mixed_dir, schema):
    bundle = trained_mixed.bundle
    frame = predict_dataset(bundle, data_dir=mixed_dir, schema=schema)
    by_mission = bundle.mission_thresholds
    assert set(by_mission) == {"KEPLER", "TESS"}
    tess = frame["mission"].astype(str).str.upper().eq("TESS")
    assert tess.any() and (~tess).any()
    assert np.allclose(frame.loc[tess, "decision_threshold"], by_mission["TESS"])
    assert np.allclose(frame.loc[~tess, "decision_threshold"], by_mission["KEPLER"])
    flagged = frame["potential_probability"] >= frame["decision_threshold"]
    assert (frame.loc[flagged, "prediction"] == "POTENTIAL").all()


def test_training_report_carries_mission_thresholds(trained_mixed):
    report = trained_mixed.report
    assert set(report["saved_mission_thresholds"]) == {"KEPLER", "TESS"}
    assert set(trained_mixed.oof_frame["mission"]) == {"KEPLER", "TESS"}


def test_evaluation_reports_each_mission(mixed, fast_config):
    result = evaluate_dataset(dataset=mixed, config=_mission_config(fast_config, minimum=2))
    table = result.mission_table()
    assert set(table["mission"]) == {"KEPLER", "TESS"}
    assert set(table["model"]) == {STACK, *fast_config.base_learners}
    assert int(table.loc[table["model"] == STACK, "n"].sum()) == len(mixed)
    assert set(result.oof_predictions["mission"]) == {"KEPLER", "TESS"}
    floor = fast_config.min_precision
    for mission, precision in result.missions_below_floor(STACK).items():
        assert mission in {"KEPLER", "TESS"}
        assert precision < floor
