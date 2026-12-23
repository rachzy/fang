import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from fang.cli import app
from fang.config import load_config
from fang.data import load_dataset
from fang.errors import DataValidationError
from fang.holdout import read_cross_ids, read_exclusions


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


@pytest.fixture
def cross(tmp_path):
    path = tmp_path / "cross_ids.csv"
    path.write_text(
        "star,tic_id,kic_id,epic_id,epic_alt,source\n"
        "KIC7,70,7,,,MAST TIC\n"
        "TIC70,70,7,,,MAST TIC\n"
        "TIC9,9,,,,MAST TIC\n"
    )
    return path


def test_other_id_of_holdout_star_refused_unless_approved(sample, cross):
    folder, manifest = sample
    manifest.write_text("star,holdout_set\nTIC70,blind\n")
    assert set(load_dataset(folder, holdout_manifest=manifest).star_id) == {"KIC7"}
    with pytest.raises(DataValidationError, match=r"same physical star as \['TIC70'\]"):
        load_dataset(folder, holdout_manifest=manifest, cross_ids=cross)
    (manifest.parent / "holdout_seen_overlaps.csv").write_text(
        "holdout_star,store_star,holdout_set,decision,decided\n"
        "TIC70,KIC7,blind,keep in training; exclude from grading,2026-12-23\n"
    )
    assert set(load_dataset(folder, holdout_manifest=manifest, cross_ids=cross).star_id) == {
        "KIC7"
    }


def test_groups_join_a_stars_ids(sample, cross):
    folder, _ = sample
    (folder / "kic 0007_20261221.csv").rename(folder / "KIC7_20261221.csv")
    frame = pd.read_csv(folder / "KIC7_20261221.csv")
    frame.to_csv(folder / "TIC70_20261221.csv", index=False)
    plain = load_dataset(folder)
    assert set(plain.group_id) == {"KIC7", "TIC70"}
    joined = load_dataset(folder, cross_ids=cross)
    assert set(joined.star_id) == {"KIC7", "TIC70"}
    assert set(joined.group_id) == {"TIC70"}
    assert joined.weights.sum() == pytest.approx(len(joined))
    assert joined.weights[joined.star_id == "KIC7"].sum() == pytest.approx(
        joined.weights[joined.star_id == "TIC70"].sum()
    )


@pytest.mark.parametrize(
    "body",
    [
        "",
        "star,tic_id\nKIC7,70\n",
        "star,tic_id,kic_id\nKIC7,x70,7\n",
        "star,tic_id,kic_id\nKIC7,70\n",
        "star,tic_id,kic_id\nEPIC5,1,2\n",
    ],
)
def test_invalid_cross_ids(tmp_path, body):
    path = tmp_path / "cross.csv"
    path.write_text(body)
    with pytest.raises(DataValidationError):
        read_cross_ids(path)
