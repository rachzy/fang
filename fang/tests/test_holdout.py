import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from fang.cli import app
from fang.config import load_config
from fang.data import load_dataset
from fang.errors import DataValidationError
from fang.holdout import read_exclusions


@pytest.fixture
def sample(tmp_path, train_dir):
    folder = tmp_path / "data"
    folder.mkdir()
    pd.concat(pd.read_csv(p) for p in train_dir.glob("*.csv")).to_csv(
        folder / "kic 0007_20261221.csv", index=False
    )
    manifest = tmp_path / "holdout.csv"
    manifest.write_text("star,holdout_set\nTIC7,blind\n")
    return folder, manifest


def test_missions_and_prediction(sample):
    folder, manifest = sample
    assert set(load_dataset(folder, holdout_manifest=manifest).star_id) == {"KIC7"}
    manifest.write_text("star,mission\nKIC7,kepler\n")
    with pytest.raises(DataValidationError, match="overlap"):
        load_dataset(folder, holdout_manifest=manifest)
    assert len(load_dataset(folder, mode="predict", holdout_manifest=manifest).star_id)


@pytest.mark.parametrize("star", ["TIC7_inverted", "tic 007", "7", "KIC7x"])
def test_even_empty_files_checked(sample, star):
    folder, manifest = sample
    (folder / f"{star}_20261221.csv").touch()
    with pytest.raises(DataValidationError, match=r"overlap|Ambiguous"):
        load_dataset(folder, holdout_manifest=manifest)


def test_mission_conflict_before_label_filter(sample):
    folder, manifest = sample
    (folder / "TIC8_20261221.csv").write_text("mission,candidate_label\nKEPLER,UNKNOWN\n")
    with pytest.raises(DataValidationError, match="Mission conflicts"):
        load_dataset(folder, holdout_manifest=manifest)


@pytest.mark.parametrize(
    "body",
    [
        None,
        "",
        "star\n",
        "foo\nTIC7",
        "star\n7",
        "star,mission\nKIC9,tess",
        "star,star\nTIC9,TIC7",
        "star\nTIC7,extra",
        'star\n"TIC7',
        "star\nTIC0",
    ],
)
def test_invalid_manifest(tmp_path, body):
    path = tmp_path / "missing.csv"
    if body is not None:
        path.write_text(body)
    with pytest.raises(DataValidationError):
        read_exclusions(path)


@pytest.mark.parametrize(
    ("command", "dest"), [("train", "--artifact-dir"), ("evaluate", "--output-dir")]
)
def test_release_cli_requires_exclusions(sample, command, dest, monkeypatch):
    folder, manifest = sample
    monkeypatch.delenv("FANG_HOLDOUT_MANIFEST", raising=False)
    args = [command, "--data-dir", str(folder), dest, str(folder.parent / "out")]
    seed = folder.parent / "seed.yaml"
    seed.write_text(yaml.safe_dump({**load_config(name="recipe-v6").data, "seed": 1}))
    for flags in [["--config-name", "recipe-v6"], ["--config", str(seed)]]:
        result = CliRunner().invoke(app, args + flags)
        assert result.exit_code == 1
        assert "requires --holdout-manifest" in result.stderr
    manifest.write_text("star\nKIC7\n")
    monkeypatch.setenv("FANG_HOLDOUT_MANIFEST", str(manifest))
    result = CliRunner().invoke(app, [*args, "--config", str(seed)])
    assert result.exit_code == 1
    assert "Holdout overlap" in result.stderr
