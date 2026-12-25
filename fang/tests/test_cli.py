"""The fang command line surface."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from fang import __version__
from fang.cli import app
from fang.service import list_runs

runner = CliRunner()


@pytest.fixture(scope="module")
def config_file(fast_config, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("config") / "fast.yaml"
    path.write_text(yaml.safe_dump(fast_config.to_dict(), sort_keys=False))
    return path


def run(*args: str):
    return runner.invoke(app, list(args))


def test_version():
    result = run("--version")
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_no_arguments_lists_every_command():
    result = run()
    for command in ("validate", "evaluate", "train", "predict", "configs"):
        assert command in result.stdout


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------
def test_validate_train_mode(train_dir):
    result = run("validate", "--data-dir", str(train_dir), "--mode", "train")
    assert result.exit_code == 0
    assert "passes the train contract" in result.stdout
    assert "accepted" in result.stdout


def test_validate_predict_mode(predict_dir):
    result = run("validate", "--data-dir", str(predict_dir), "--mode", "predict")
    assert result.exit_code == 0
    assert "passes the predict contract" in result.stdout


def test_validate_json_output(train_dir):
    result = run("validate", "--data-dir", str(train_dir), "--mode", "train", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["n_stars"] == 12


def test_validate_reports_a_clean_error_on_empty_directory(tmp_path):
    result = run("validate", "--data-dir", str(tmp_path))
    assert result.exit_code == 1
    assert "No candidate CSV files found" in result.stderr
    assert "<star-name>_<YYYYMMDD>.csv" in result.stderr
    assert "Traceback" not in result.stderr


def test_validate_rejects_unlabelled_data_in_train_mode(predict_dir):
    result = run("validate", "--data-dir", str(predict_dir), "--mode", "train")
    assert result.exit_code == 1
    assert "candidate_label" in result.stderr
    assert "detection_status" in result.stderr


# ---------------------------------------------------------------------------
# evaluate / train / predict
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def evaluate_output(train_dir, config_file, tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("cli-eval") / "report"
    result = run(
        "evaluate",
        "--data-dir", str(train_dir),
        "--output-dir", str(output),
        "--config", str(config_file),
        "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    runs = [path for path in output.iterdir() if path.is_dir()]
    assert len(runs) == 1
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", runs[0].name)
    assert str(runs[0]) in result.stdout
    assert "AP pooled" in result.stdout and "AP mean" in result.stdout
    assert "Individual outer-fold AP" in result.stdout
    return runs[0]


def test_evaluate_writes_metrics_and_plots(evaluate_output):
    for name in (
        "metrics.json",
        "model_comparison.csv",
        "fold_average_precision.csv",
        "oof_predictions.csv",
        "per_star.csv",
        "permutation_importance.csv",
        "permutation_importance_summary.csv",
        "provenance.json",
    ):
        assert (evaluate_output / name).is_file(), name
    plots = sorted(p.name for p in (evaluate_output / "plots").glob("*.png"))
    assert plots == [
        "average_precision.png",
        "calibration.png",
        "model_comparison.png",
        "permutation_importance.png",
        "precision_recall.png",
        "roc.png",
        "score_separation.png",
    ]


def test_evaluate_metrics_are_readable(evaluate_output):
    payload = json.loads((evaluate_output / "metrics.json").read_text())
    assert payload["pooled_metrics"]["stack"]["n"] > 0
    assert payload["n_outer_folds"] >= 3
    assert "fold_ap_summary" in payload
    provenance = json.loads((evaluate_output / "provenance.json").read_text())
    assert provenance["run_id"] == evaluate_output.name


def test_repeated_evaluation_preserves_existing_reports(
    train_dir, config_file, evaluate_output
):
    base = evaluate_output.parent
    original = {p.relative_to(evaluate_output): p.read_bytes()
                for p in evaluate_output.rglob("*") if p.is_file()}
    # Reports from before timestamped directories also remain untouched.
    legacy = base / "metrics.json"
    legacy.write_text('{"legacy": true}\n')
    result = run(
        "evaluate", "--data-dir", str(train_dir), "--output-dir", str(base),
        "--config", str(config_file), "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    runs = [p for p in base.iterdir() if p.is_dir()]
    assert len(runs) == 2
    assert legacy.read_text() == '{"legacy": true}\n'
    for path, content in original.items():
        assert (evaluate_output / path).read_bytes() == content
    newest = next(p for p in runs if p != evaluate_output)
    assert str(newest) in result.stdout
    assert (newest / "metrics.json").is_file()


@pytest.fixture(scope="module")
def trained_dir(train_dir, config_file, tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("cli-artifacts")
    result = run(
        "train",
        "--data-dir", str(train_dir),
        "--artifact-dir", str(base),
        "--config", str(config_file),
        "--skip-evaluation",
        "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    runs = [p for p in base.iterdir() if p.is_dir()]
    assert len(runs) == 1, "one run directory per training run"
    return runs[0]


def test_train_creates_a_run_directory_with_a_model(trained_dir):
    assert (trained_dir / "model.joblib").is_file()
    summary = json.loads((trained_dir / "summary.json").read_text())
    assert summary["run_id"] == trained_dir.name
    assert summary["crossfit_precision"] > 0


def test_predict_writes_a_consolidated_csv(trained_dir, predict_dir, tmp_path):
    output = tmp_path / "predictions.csv"
    result = run(
        "predict",
        "--model-dir", str(trained_dir),
        "--data-dir", str(predict_dir),
        "--output", str(output),
    )
    assert result.exit_code == 0, result.stdout
    assert "POTENTIAL" in result.stdout
    assert "not a confirmation" in result.stdout

    frame = pd.read_csv(output)
    marks = frame["host_check"].value_counts()
    assert f"which star? : {marks.get('WHICH_STAR', 0)}" in result.stdout
    assert f"unchecked   : {marks.get('UNCHECKED', 0)}" in result.stdout
    assert len(frame) > 0
    assert set(frame["prediction"]) <= {"POTENTIAL", "UNLIKELY"}
    assert frame["model_run_id"].nunique() == 1


def test_predict_reports_a_clean_error_for_a_missing_model(predict_dir, tmp_path):
    result = run(
        "predict",
        "--model-dir", str(tmp_path / "nowhere"),
        "--data-dir", str(predict_dir),
        "--output", str(tmp_path / "out.csv"),
    )
    assert result.exit_code == 1
    assert "model.joblib" in result.stderr
    assert "Traceback" not in result.stderr


def test_repeated_training_never_overwrites_a_previous_run(
    train_dir, config_file, trained_dir
):
    """Runs are immutable: a second run lands in its own run-id directory."""
    base = trained_dir.parent
    result = run(
        "train",
        "--data-dir", str(train_dir),
        "--artifact-dir", str(base),
        "--config", str(config_file),
        "--skip-evaluation",
        "--quiet",
    )
    assert result.exit_code == 0, result.stdout

    runs = sorted(p for p in base.iterdir() if p.is_dir())
    assert len(runs) == 2
    assert trained_dir in runs
    assert (trained_dir / "model.joblib").is_file()


# ---------------------------------------------------------------------------
# configs / --config-name
# ---------------------------------------------------------------------------
def test_configs_prints_one_name_per_line():
    result = run("configs")
    assert result.exit_code == 0
    names = result.stdout.splitlines()
    assert names[0] == "default"
    assert "recipe-v3" in names


def test_configs_json_is_an_array():
    result = run("configs", "--json")
    assert result.exit_code == 0
    assert json.loads(result.stdout) == run("configs").stdout.splitlines()


@pytest.mark.parametrize("command", ["train", "evaluate"])
def test_unknown_config_name_lists_the_available_ones(command, train_dir, tmp_path):
    destination = "--artifact-dir" if command == "train" else "--output-dir"
    result = run(
        command, "--data-dir", str(train_dir), destination, str(tmp_path),
        "--config-name", "nope", "--quiet",
    )
    assert result.exit_code == 1
    assert "Unknown config name 'nope'" in result.stderr
    assert "default, recipe-v3, recipe-v4, recipe-v5, recipe-v6" in result.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("command", ["train", "evaluate"])
def test_config_and_config_name_are_mutually_exclusive(command, train_dir, config_file, tmp_path):
    destination = "--artifact-dir" if command == "train" else "--output-dir"
    result = run(
        command, "--data-dir", str(train_dir), destination, str(tmp_path),
        "--config", str(config_file), "--config-name", "default", "--quiet",
    )
    assert result.exit_code == 1
    assert "mutually exclusive" in result.stderr


def test_train_resolves_config_name(train_dir, fast_config, tmp_path, monkeypatch):
    from fang import cli

    seen = {}

    def fake_load_config(path=None, overrides=None, name=None):
        seen["args"] = (path, name)
        return fast_config

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    result = run(
        "train", "--data-dir", str(train_dir), "--artifact-dir", str(tmp_path),
        "--config-name", "recipe-v3", "--skip-evaluation", "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    assert seen["args"] == (None, "recipe-v3")


# ---------------------------------------------------------------------------
# train --run-id, detached safety
# ---------------------------------------------------------------------------
RUN_ID = "20261030T120000Z-a1b2c3d4"


@pytest.fixture(scope="module")
def named_run(train_dir, config_file, tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("cli-named")
    result = run(
        "train",
        "--data-dir", str(train_dir),
        "--artifact-dir", str(base),
        "--config", str(config_file),
        "--run-id", RUN_ID,
        "--skip-evaluation",
        "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    assert f"Trained run {RUN_ID}" in result.stdout
    return base / RUN_ID


def test_custom_run_id_names_the_run_and_is_listed(named_run):
    assert [p.name for p in named_run.parent.iterdir()] == [RUN_ID]
    summary = json.loads((named_run / "summary.json").read_text())
    assert summary["run_id"] == RUN_ID
    assert not (named_run / "evaluation").exists()
    [info] = list_runs(named_run.parent)
    assert info.run_id == RUN_ID
    assert info.created_at == "2026-10-30T12:00:00Z"


def test_default_run_id_is_still_generated(trained_dir):
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", trained_dir.name)
    assert trained_dir.name in {info.run_id for info in list_runs(trained_dir.parent)}


def _fail_if_called(*args, **kwargs):
    raise AssertionError("training work started before the run id was checked")


@pytest.mark.parametrize(
    "run_id",
    ["latest", "20261030T120000Z", "20261030T120000Z-XYZ", "20261399T120000Z-ab", "../x"],
)
def test_invalid_run_id_is_rejected_before_loading_data(run_id, train_dir, tmp_path, monkeypatch):
    from fang import cli

    monkeypatch.setattr(cli, "load_dataset", _fail_if_called)
    monkeypatch.setattr(cli, "train_model", _fail_if_called)
    result = run(
        "train", "--data-dir", str(train_dir), "--artifact-dir", str(tmp_path),
        "--run-id", run_id, "--quiet",
    )
    assert result.exit_code == 1
    assert "Invalid run id" in result.stderr
    assert "Traceback" not in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_existing_run_id_is_rejected_before_loading_data(named_run, train_dir, monkeypatch):
    from fang import cli

    monkeypatch.setattr(cli, "load_dataset", _fail_if_called)
    result = run(
        "train", "--data-dir", str(train_dir), "--artifact-dir", str(named_run.parent),
        "--run-id", RUN_ID, "--quiet",
    )
    assert result.exit_code == 1
    assert "already exists" in result.stderr
    assert "--overwrite" in result.stderr


def test_overwrite_replaces_an_existing_run(train_dir, config_file, tmp_path):
    stale = tmp_path / RUN_ID
    stale.mkdir()
    (stale / "stale.txt").write_text("old")
    result = run(
        "train", "--data-dir", str(train_dir), "--artifact-dir", str(tmp_path),
        "--config", str(config_file), "--run-id", RUN_ID, "--overwrite",
        "--skip-evaluation", "--quiet",
    )
    assert result.exit_code == 0, result.stdout
    assert [p.name for p in tmp_path.iterdir()] == [RUN_ID]
    assert not (stale / "stale.txt").exists()
    assert (stale / "model.joblib").is_file()


def test_unexpected_training_failure_exits_non_zero_and_leaves_no_run(
    train_dir, config_file, tmp_path, monkeypatch
):
    from fang import training

    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(training, "_summary", boom)
    result = run(
        "train", "--data-dir", str(train_dir), "--artifact-dir", str(tmp_path),
        "--config", str(config_file), "--run-id", RUN_ID, "--skip-evaluation", "--quiet",
    )
    assert result.exit_code != 0
    assert list(tmp_path.iterdir()) == []
    assert list_runs(tmp_path) == []


def test_training_rejects_changed_labels_before_fitting(tmp_path, schema):
    data = schema.to_dict()
    data["label_mapping"] = {k: 1 - v for k, v in data["label_mapping"].items()}
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(data))
    result = run(
        "train", "--data-dir", str(tmp_path), "--schema", str(path),
        "--artifact-dir", str(tmp_path / "models"),
    )
    assert result.exit_code != 0
    assert "Incompatible training schema" in result.output
