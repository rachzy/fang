"""The strict allowlist: what a model may see, and what it must never see."""

from __future__ import annotations

import pytest
import yaml

from fang.data import load_dataset
from fang.errors import ConfigError
from fang.schema import load_schema

WITHHELD = {
    "supervision": ["candidate_label", "detection_status", "matched_target",
                    "matched_period_ratio", "fp_source", "candidate_label_original",
                    "relabel_reason", "fp_subtype", "fp_subtype_strength",
                    "epoch_residual_hours", "epoch_check", "archive_planet_check"],
    "stratum": ["mission"],
    "pipeline_control": ["mes_threshold_used", "is_provisional_detection",
                         "secondary_scan_trials", "cadence_hours"],
    "stellar_context": ["semi_major_axis_au", "orbital_speed_kms", "insolation_earth",
                        "equilibrium_temp_k"],
    "blend": ["centroid_offset_arcsec", "centroid_offset_err_arcsec",
              "min_neighbour_required_depth", "min_neighbour_sep_arcsec", "n_neighbours"],
    "eb_phase_curve": ["ellipsoidal_amp_ppm", "ellipsoidal_snr", "beaming_amp_ppm",
                       "beaming_snr", "reflection_amp_ppm", "reflection_snr",
                       "ellipsoidal_depth_ratio", "secondary_depth_upper_3sigma",
                       "secondary_depth_limit_ratio"],
    "twin": ["n_twin_tois", "twin_toi", "twin_tic", "twin_sep_arcsec", "twin_period_ratio",
             "twin_epoch_gap_hours", "twin_toi_created", "twin_table_date", "twin_as_of"],
    "non_generalizable": ["t0"],
    "alias": ["duration_days", "scale_skewness", "scale_kurtosis",
              "scale_outlier_resistance", "snr_per_transit_mean",
              "snr_per_transit_std", "planet_radius_rjup", "rho_star_transit"],
}


def test_schema_is_versioned(schema):
    assert isinstance(schema.schema_version, int)
    assert schema.schema_version >= 1


@pytest.mark.parametrize(
    ("group", "columns"), [(group, columns) for group, columns in WITHHELD.items()]
)
def test_withheld_groups_are_declared_and_excluded(schema, group, columns):
    assert list(schema.excluded_columns[group]) == columns
    for column in columns:
        assert column not in schema.feature_columns


def test_no_withheld_column_reaches_the_feature_matrix(train_dir, schema):
    """The one check that matters: the model's input columns."""
    dataset = load_dataset(train_dir, mode="train", schema=schema)
    for column in schema.withheld_columns:
        assert column not in dataset.features.columns
    assert tuple(dataset.features.columns) == tuple(schema.feature_columns)


def test_feature_matrix_excludes_provenance_columns(train_dir, schema):
    dataset = load_dataset(train_dir, mode="train", schema=schema)
    for column in ("source_file", "star_id", "row_index"):
        assert column not in dataset.features.columns


def test_target_and_status_are_mapped_not_modelled(schema):
    assert schema.target_column == "candidate_label"
    assert schema.status_column == "detection_status"
    assert schema.label_mapping == {"CONFIRMED": 1, "FALSE-POSITIVE": 0}


def test_known_columns_cover_features_and_exclusions(schema):
    known = set(schema.known_columns)
    assert known == set(schema.feature_columns) | set(schema.withheld_columns)
    assert len(known) == len(schema.feature_columns) + len(schema.withheld_columns)


def _write(tmp_path, payload):
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def test_overlapping_feature_and_exclusion_is_rejected(tmp_path, schema):
    payload = schema.to_dict()
    payload["excluded_columns"]["alias"].append(payload["feature_columns"][0])
    with pytest.raises(ConfigError, match="both feature_columns and excluded_columns"):
        load_schema(_write(tmp_path, payload))


def test_duplicate_feature_is_rejected(tmp_path, schema):
    payload = schema.to_dict()
    payload["feature_columns"].append(payload["feature_columns"][0])
    with pytest.raises(ConfigError, match="Duplicate entries"):
        load_schema(_write(tmp_path, payload))


def test_label_mapping_must_be_binary(tmp_path, schema):
    payload = schema.to_dict()
    payload["label_mapping"] = {"CONFIRMED": 1, "FALSE-POSITIVE": 2}
    with pytest.raises(ConfigError, match=r"exactly the values"):
        load_schema(_write(tmp_path, payload))


def test_missing_schema_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_schema(tmp_path / "nope.yaml")


def test_cadence_hours_is_not_a_feature(schema):
    """On TESS, 0.500 h marked 30-min FFI stars, none of them planet hosts in the 2026-11-10 set."""
    assert "cadence_hours" not in schema.feature_columns
    assert "cadence_hours" in schema.withheld_columns


@pytest.mark.parametrize(
    ("star_id", "expected"),
    [("TIC123456", "TESS"), ("KIC5088536", "KEPLER"), ("Kepler-10", "KEPLER")],
)
def test_mission_is_inferred_from_the_star_id(schema, star_id, expected):
    assert schema.infer_mission(star_id) == expected


def test_mission_column_cannot_be_a_feature(tmp_path, schema):
    payload = schema.to_dict()
    payload["excluded_columns"]["stratum"] = []
    payload["feature_columns"].append("mission")
    with pytest.raises(ConfigError, match="must not be a feature"):
        load_schema(_write(tmp_path, payload))


def test_mission_default_must_be_a_listed_mission(tmp_path, schema):
    payload = schema.to_dict()
    payload["missions"]["default"] = "K2"
    with pytest.raises(ConfigError, match="not in values"):
        load_schema(_write(tmp_path, payload))
