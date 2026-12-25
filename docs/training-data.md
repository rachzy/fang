# Training data

- **Source.** Almost all of `data/processed/` is produced by Shaula (`rachzy/shaula`), the upstream detection and
  feature-extraction pipeline: it finds transit candidates in Kepler light curves and computes their features.
  fang does no light-curve processing or downloading; it consumes Shaula's tables as they are.
- **Getting it.** Since 2026-12-15 Shaula no longer tracks `data/extracted/` in git: it commits the same data as
  Parquet under `data/store/` (`features/<batch>.parquet`, one row per candidate, plus `files/<batch>.parquet`,
  which lets `unpack` rewrite every CSV byte-for-byte; Shaula's `docs/data.md` has the details). fang reads only
  per-star CSVs in one flat directory (`discover_files` does not recurse), so unpack first:

  ```bash
  git clone https://github.com/rachzy/shaula && cd shaula
  uv sync && uv run shaula-data unpack     # writes data/extracted/ (re-run after every pull)
  mkdir -p ../fang/data/processed/train
  cp data/extracted/KIC*.csv ../fang/data/processed/train/
  for d in data/extracted/tess-*/; do cp "$d"TIC*.csv ../fang/data/processed/train/; done
  ```

  Batches are `kepler` (the `KIC*` CSVs at the top of `data/extracted/`) and one subfolder per TESS pull
  (`tess-train-20261110`, `tess-recall-20261128[-ffi]`, `tess-precision-20261213[-ffi]`, `tess-lowmes-20261215`).
  File names never collide across batches; skip the done lists and logs, which are not CSVs. On Shaula `e64a296`
  (PR 46, epoch check) this gives 3,643 files, 1,788 stars and 7,396 labelled rows (831 CONFIRMED), and passes
  `fang validate --mode train` on schema v7. For quick analysis without unpacking,
  `pd.read_parquet("data/store/features")` gives every row with `batch`, `star`, `inverted`, `run_date`,
  `source_file` and `row` in front of the feature columns (a column a batch never had is null there).
- **Missions.** Kepler (`KIC*` files) and, since 2026-11-11, TESS (`TIC*` files, Shaula branch
  `feature/tess-lightcurves`, `data/extracted/tess-train-20261110/`, labelled against the TOI catalogue). TESS rows
  are rebinned to Kepler's long cadence by Shaula. UNKNOWN rows on `toi_fp` stars that directly match an
  FP-dispositioned TOI are not-planets and should be labelled FALSE-POSITIVE (`fp_source: toi:fp`); Shaula's
  `viable`/alias relabels stay UNKNOWN. Files Shaula relabelled carry `candidate_label_original` and
  `relabel_reason` (withheld).
- **Shape.** One CSV per star, named `<star-name>_<YYYYMMDD>.csv`; everything before the last underscore is the
  `star_id`. `<star-name>_inverted_<YYYYMMDD>.csv` holds false positives from the inverted light curve and keeps
  the same `star_id`, so folds never split a star from its copy. `<star-name>-koi.csv` is the star's KOI catalogue
  extract and is ignored. A blank file means Shaula found no candidates. Each row's `fp_source` says how its
  label was matched and is withheld as supervision; `UNKNOWN` labels are dropped for training.
- **Size.** One row per candidate signal. On Shaula `b097c01` (2026-12-15): 1,789 stars (Kepler and TESS), 7,440
  labelled rows, 875 CONFIRMED and 6,565 false positives (about 7.5:1), so metrics are still noisy per mission.
- **Columns.** 42 numeric features reach a model (`feature_columns` in `schema.yaml`): orbital and transit shape
  (`period_days`, `duration_hours`, `vshape_metric`, `ingress_egress_asymmetry`), signal strength (`MES`, `SES_*`,
  `snr_global`, `cdpp_*`), noise and autocorrelation (`local_noise`, `acf_lag_*`), false-positive diagnostics
  (`secondary_depth*`, `odd_even_depth_ratio`), eclipsing-binary checks added 2026-10-27 (`log_rho_ratio`, the
  transit-implied over catalogue stellar density; `even_odd_depth_diff_sigma`; `secondary_max_snr_any_phase`,
  `secondary_phase`, `secondary_depth_ratio` from a secondary search at all phases) and `planet_radius_rearth`. Everything else Shaula emits is listed
  under `excluded_columns` with the reason (labels, pipeline settings, `t0`, unit-converted aliases, and the noisy
  blend offset `centroid_offset_arcsec`); schema v5 added the blend diagnostics `centroid_shift_sigma` and `crowdsap`
  as features; schema v6 accepts and withholds Shaula's EB phase-curve, secondary-limit and neighbour columns
  (they did not lift TESS in the 2026-12-15 evaluation); schema v7 accepts and withholds Shaula's epoch check
  (`epoch_residual_hours`, `epoch_check`); schema v8 accepts and withholds the blind sets' Exoplanet Archive check
  (`archive_planet_check`); schema v10 accepts and withholds the twin check (`n_twin_tois` and eight more), which only
  fills `host_check` in the predictions; an unknown column is rejected until the schema is updated.
  Shaula's per-star Gaia binarity table (`data/stars/gaia_binarity.csv`) is not read.
- **Labels.** `candidate_label` maps `CONFIRMED -> 1`, `FALSE-POSITIVE -> 0`, from the literature cross-match.
  `detection_status` (`accepted`, `rejected`, `provisional`, `harmonic_duplicate`) is Shaula's own verdict and is
  never a feature. Since Shaula PR 46 a CONFIRMED match must also share a transit with the catalogue planet
  (`epoch_check`); period-only matches that don't are UNKNOWN. The KIC dataset is imbalanced towards false positives (about 6:1); the ratio of FP to TP is a known weak point.
- Every labelled row feeds base learners, the meta-model, threshold selection and reported metrics alike, because
  `predict` scores every row too. An earlier rule that dropped rows below `mes_threshold_used` from the meta stage
  was removed once those rows turned out to be almost all false positives.
- `NaN` is allowed and imputed inside folds; infinities, duplicate rows and empty features are rejected at load.

## Gate 3 release preflight

Wait for a READY Shaula snapshot with a pinned revision, verified checksums,
cohort CSV, label audit and exclusion manifest. Unpack in a clean workspace.
Use a new, flat directory containing only the audited KIC and TIC candidate
CSVs. Check for filename collisions before copying and reconcile the staged
file list and cohorts against the snapshot. Exclude EPW and blind data.

On the authorized training host, set DATA to that absolute directory and
export the verified manifest for the entire evaluation and training shell.

```bash
export FANG_HOLDOUT_MANIFEST=/absolute/path/to/shaula/data/targets/holdout_stars.csv
export FANG_CROSS_IDS=/absolute/path/to/shaula/data/stars/cross_ids.csv
uv run fang validate --mode train --data-dir "${DATA:?}" \
  --holdout-manifest "${FANG_HOLDOUT_MANIFEST:?}" --cross-ids "${FANG_CROSS_IDS:?}"
```

`--cross-ids` (Shaula PR 52, 2026-12-23) matches holdout stars by physical star: a KIC file of a star held out
under its TIC ID is refused unless `holdout_seen_overlaps.csv`, next to the manifest, approves the pair (15 pairs,
kept in training and excluded from grading). It also groups folds and star weights by physical star; on Shaula
`635712c5` the 2,576 star IDs form 2,554 physical stars. Leave it out only to reproduce an earlier run.

The evaluate and train commands require the manifest for recipe-v6 including
YAML copies differing only in seed. Supply the same option explicitly or
keep the variable exported. The check uses Shaula's CSV column `star`
(e.g. `TIC123`), verifies `mission` when present, and treats case, spaces
between prefix and digits, leading zeros and inverted variants consistently.
It includes empty files and unlabelled candidates. Prediction remains unrestricted.

Verify at least 600 confirmed TESS planets and 300 distinct toi:fp TOIs
excluding false alarms in the audit before evaluation. Validation alone
does not establish those counts or certify the provenance of the manifest.
