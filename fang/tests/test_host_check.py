"""The "which star?" mark: a flag whose signal is also a TOI on another star of the same pixel."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from fang.data import load_dataset
from fang.errors import DataValidationError
from fang.predict import CLEAR, UNCHECKED, WHICH_STAR, host_check, predict_dataset
from fang.schema import load_schema, schema_from_mapping
from fang.tests.conftest import write_synthetic_dataset
from fang.training import POTENTIAL, UNLIKELY, train_model, write_training_artifacts

TWIN_COLUMNS = list(load_schema().excluded_columns.get("twin", ()))


def _check(prediction: str, **twin) -> object:
    return host_check(pd.DataFrame([{"prediction": prediction, **twin}]))[0]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("n_twins", "separation", "expected"),
    [
        (0, np.nan, CLEAR),
        (1, 3.5, WHICH_STAR),
        (1, 0.5, WHICH_STAR),
        # Closer than 0.5 arcsec is one star with two TIC IDs.
        (1, 0.49, CLEAR),
        (1, 0.0, CLEAR),
        # Only the nearest twin is described, so a second one may be another star.
        (2, 0.0, WHICH_STAR),
        (np.nan, np.nan, UNCHECKED),
    ],
)
def test_flag_is_checked_against_its_twins(n_twins, separation, expected):
    assert _check(POTENTIAL, n_twin_tois=n_twins, twin_sep_arcsec=separation) == expected


def test_flag_without_twin_columns_is_unchecked():
    assert _check(POTENTIAL) == UNCHECKED


def test_row_that_is_not_a_flag_gets_no_mark():
    assert _check(UNLIKELY, n_twin_tois=1, twin_sep_arcsec=3.5) is None


# ---------------------------------------------------------------------------
# Through a trained model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_synthetic_dataset(tmp_path_factory.mktemp("host-check"))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, data_dir, fast_config):
    run = train_model(
        dataset=load_dataset(data_dir, mode="train"), config=fast_config, run_evaluation=False
    )
    artifacts = tmp_path_factory.mktemp("artifacts")
    write_training_artifacts(run, artifacts)
    return artifacts / run.bundle.run_id


@pytest.fixture(scope="module")
def older_run_dir(tmp_path_factory, run_dir):
    """The same model, saved under the schema that did not know the twin columns."""
    payload = joblib.load(run_dir / "model.joblib")
    data = payload["schema"].to_dict()
    data["schema_version"] = 8
    data["excluded_columns"].pop("twin", None)
    payload["schema"] = schema_from_mapping(data)
    payload["schema_version"] = 8
    directory = tmp_path_factory.mktemp("older")
    joblib.dump(payload, directory / "model.joblib")
    return directory


def _rewrite(source, target, change):
    for path in source.glob("*.csv"):
        change(pd.read_csv(path)).to_csv(target / path.name, index=False)
    return target


def _without_twins(frame):
    return frame.drop(columns=TWIN_COLUMNS)


def _with_a_twin(frame):
    return frame.assign(n_twin_tois=1, twin_sep_arcsec=3.5)


def test_twin_columns_change_no_score_or_flag(run_dir, data_dir, tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "twins").mkdir()
    plain = predict_dataset(run_dir, _rewrite(data_dir, tmp_path / "plain", _without_twins))
    twins = predict_dataset(run_dir, _rewrite(data_dir, tmp_path / "twins", _with_a_twin))

    scores = [c for c in plain if c.startswith("prob_")]
    same = [*scores, "potential_probability", "decision_threshold", "prediction"]
    pd.testing.assert_frame_equal(plain[same], twins[same], check_exact=True)
    flagged = plain["prediction"] == POTENTIAL
    assert flagged.any()
    assert set(plain.loc[flagged, "host_check"]) == {UNCHECKED}
    assert set(twins.loc[flagged, "host_check"]) == {WHICH_STAR}
    assert twins.loc[~flagged, "host_check"].isna().all()


def test_older_model_reads_files_with_the_twin_columns(
    older_run_dir, run_dir, data_dir, tmp_path
):
    files = _rewrite(data_dir, tmp_path, _with_a_twin)
    older = predict_dataset(older_run_dir, files)
    current = predict_dataset(run_dir, files)
    pd.testing.assert_frame_equal(older, current, check_exact=True)


def test_older_model_still_refuses_a_column_no_schema_knows(older_run_dir, data_dir, tmp_path):
    files = _rewrite(data_dir, tmp_path, lambda frame: frame.assign(mystery=1.0))
    with pytest.raises(DataValidationError, match="mystery"):
        predict_dataset(older_run_dir, files)
