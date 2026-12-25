# fang

Star-grouped stacked classifier that screens transit exoplanet candidates. Formerly `transit-exoplanet-ml`.
The package, the distribution and the CLI command are all named `fang` (the import name used to be `src`).
Its output, `potential_probability`, is a screening score learned from literature labels, not a confirmation.

## Layout

- `fang/` - library and CLI (`cli.py`); tests live in `fang/tests/`
- `fang/service.py` - the surface a gRPC service consumes
- `fang/resources/schema.yaml` - the feature schema; `fang/resources/config.yaml` - model, CV and tuning config
  (`default`); `fang/resources/configs/*.yaml` - named configs for `--config-name` (e.g. the frozen `recipe-v3`)
- `data/processed/{train,test}/` - per-star candidate CSVs; `data/literature/` - confirmed-planet catalogs (all `data/**/*.csv` are git-ignored)
- `fang/scripts/`, `fang/utils/` - grade predictions / extractions against `data/literature`
- `models/<run_id>/` - training output; `reports/` - evaluation output (both git-ignored)
- `plans/` - local, git-ignored working notes

## Training data

See [docs/training-data.md](docs/training-data.md): source (mostly Shaula, `rachzy/shaula`), file layout,
features and labels. Shaula keeps its data in git as Parquet (`data/store/`, one pair per batch, since 2026-12-15);
fang still reads per-star CSVs, so run `uv run shaula-data unpack` in a Shaula checkout and copy the CSVs flat into
one fang data directory (steps in the doc). Never point fang at `data/store/` itself.

## The model

The architecture is under active iteration: which base learners run, the meta-learner, the grids and the
selection rule may all change. Treat `fang/resources/config.yaml` as the source of truth and read it before
describing the current model. README and MODEL_CARD lag behind in places (they still name the RBF SVM and logistic
regression as active base learners).

- **Base learners** (`models.py`, registry `_ESTIMATORS`): LightGBM, CatBoost and ExtraTrees are active; RBF SVM
  (Platt-calibrated) and logistic regression are supported but commented out in the config. Each gets its own
  preprocessing (`preprocessing.py`): none for the gradient-boosted models (native `NaN` handling), degenerate-column
  drop plus median imputation with missing indicators for ExtraTrees, plus `RobustScaler` for SVM/LR.
- **Stack** (`stacking.py`, `fit_stack`): an L2 logistic-regression meta-learner over the base learners'
  out-of-fold probabilities, and nothing else. The same routine builds every evaluation fold and the shipped model.
- **Weights.** `star_balanced_weights` gives every star the same total weight in every fit, recomputed per
  subset. Thresholds, metrics and tuning count candidates (`objective.weighted_metrics: false`, chosen
  2026-10-25: star weights made a lone FP on its star count as six planets). No automatic class weighting.
- **Tuning.** Seeded (`seed: 42`), deterministic sampling of `n_candidates` from each grid, scored by inner grouped
  CV on `objective.metric` (average precision). `recall_at_precision` is reported, not optimised: it swings on
  single heavily weighted rows.
- **Threshold.** Per model, the highest-recall threshold that keeps precision >= `objective.min_precision` (0.95)
  on cross-fitted training rows, taken as the median over `objective.threshold_resamples` star-bootstrap resamples
  (a single-sample cutoff jumped with one row near the top). False positives are the costly error. Each mission
  with >= `objective.mission_min_positives` positives gets its own threshold (others use the pooled one): one
  pooled cutoff held Kepler at 0.97 precision but TESS at 0.87 (2026-11-11). `evaluate` writes `per_mission.csv`.
- **Missions.** Kepler and TESS rows train one model; `mission` is never a feature. It comes from the data's
  `mission` column, else the star-id prefix (`TIC` -> TESS), else KEPLER (schema `missions`).
- **Selection** (`training.py`, `choose_model`): every candidate (`stack` and each base learner) is fitted and kept
  in the bundle; the best `selection.metric` (average precision, pooled held-out) ships as `selected_model`.
  In recent nested evaluations the stack scores at or just below LightGBM on AP but flags more planets at its
  threshold; `recipe-v6` pins it (`selection.strategy: stack`, 2026-12-15, four seeds in its header).
- **Evaluation** (`evaluate.py`): nested `StratifiedGroupKFold` grouped by `star_id` (5 outer, 3 inner; never
  below 3/2, else `DataDiversityError`). Never split candidates of one star across folds: they share a light curve. With `--cross-ids`
  (`FANG_CROSS_IDS`, Shaula's `data/stars/cross_ids.csv`, 2026-12-23) folds and star weights group by physical
  star, so a star's KIC and TIC files stay together, and another ID of a holdout star is refused unless
  `holdout_seen_overlaps.csv` next to the manifest approves the pair. Without it, grouping is by `star_id` (recipe
  reproductions).
  Reports star-bootstrap CIs, permutation importance on held-out stars, calibration and per-star tables.

## Libraries

- **scikit-learn** - pipelines, imputation/scaling, `StratifiedGroupKFold`, ExtraTrees, SVC, logistic regression
  (base and meta), `CalibratedClassifierCV`, metrics. Custom transformers follow the sklearn estimator API.
- **LightGBM**, **CatBoost** - gradient-boosted base learners, fed raw features; keep them single-threaded and
  deterministic (`n_jobs`/`thread_count: 1`) so runs reproduce.
- **pandas**, **NumPy**, **SciPy** - loading and validating CSVs (`data.py`), arrays for every fit, metric helpers.
- **joblib** - serialises `ModelBundle` to `model.joblib`. Pickles: only load trusted bundles.
- **PyYAML** - schema, config and run sidecars (`config.resolved.yaml`, `feature_schema.yaml`).
- **Typer** - the CLI in `cli.py`. **matplotlib** - report plots (`plots.py`).
- Dev: **pytest**, **coverage**, **ruff** (rules `E F I UP B SIM RUF`, line length 100). Managed with **uv**;
  `uv.lock` is committed. Python 3.11-3.14.

## Contracts

- **`list_runs()` only returns runs that are safe to serve**: bundle present, run id matching
  `RUN_ID_PATTERN`, sidecars parsing to mappings with a finite numeric threshold, a numeric schema version
  and a non-empty `selected_model`; it also range-checks sidecar values (threshold in [0, 1], int32
  `schema_version`, optional `mission_thresholds` each in [0, 1]) and requires a compatible schema (only version and excluded metadata may differ). Everything else is skipped, with `logger.debug` when sidecars are not
  written yet and `logger.warning` when they are malformed. It must never load `model.joblib`: it sits on a
  request path. This took three rounds of hardening; do not loosen it without reading why
  (`git log -- fang/service.py`).
- **Schema.** `fang/resources/schema.yaml` is the contract with Shaula, the upstream feature-extraction
  pipeline. Bump `schema_version` whenever `feature_columns` changes. v4 (2026-11-11) dropped `cadence_hours`
  (0.500 h marked TESS FFI stars, all negatives) and accepts `mission` plus Shaula's relabel columns. v5
  (2026-12-14) adds Shaula's blend columns `centroid_shift_sigma` and `crowdsap` (NaN on QLP files), withholds
  `centroid_offset_arcsec` (group `blend`: noisy for shallow signals, it cost TESS precision) and
  `fp_subtype`/`fp_subtype_strength`. Its recipe is `recipe-v5`: recipe v4 with `min_precision` 0.96, since at
  0.95 held-out TESS precision with the blend features sat on the floor. `recipe-v6` is recipe v5 shipping the stack.
  v6 (2026-12-15) accepts and withholds Shaula's EB phase-curve, secondary-limit, neighbour and offset-error columns
  (groups `blend`, `eb_phase_curve`): as features they left TESS AP flat and cut recall at the threshold.
  v7 (2026-12-18) accepts and withholds Shaula's epoch check (`epoch_residual_hours`, `epoch_check`, supervision):
  CONFIRMED rows that match a planet's period but not its transit times are now UNKNOWN (Shaula PR 46).
  v8 (2026-12-22) accepts and withholds `archive_planet_check` (supervision), the Exoplanet Archive check that
  Shaula's blind sets carry for unmatched detections on planet hosts (Shaula PR 51); features are unchanged.
  v10 (2026-12-25; v9 is the ground branch's) accepts and withholds Shaula's twin check (group `twin`, Shaula PR 57):
  another TOI with the same signal on a star of the same TESS pixel. `predict` writes `host_check` from it for each flag:
  `WHICH_STAR`, `CLEAR` (checked, none known) or `UNCHECKED`. It never changes a score or `prediction`, and one star under
  two TIC IDs (under 0.5 arcsec) is not marked. Features are unchanged.
  `predict_dataset` hard-fails on a mismatch between the data and the model. A model accepts the withheld columns of the
  installed schema too, so an older model reads newer files as long as its features are unchanged.
- **Pre-rename models.** Bundles trained when the import name was `src` cannot be unpickled and must be
  retrained; `ModelBundle.load` reports this as `SchemaVersionError`.
- **Runs are immutable.** Each training run is a directory `models/<run_id>/`. `models/` is git-ignored.

## Git

- Commit messages: `type: brief message` (`feat`, `fix`, `docs`, `refactor`, ...). One commit per logical change.
- No attribution trailers: never add `Co-Authored-By` (or "Co-authored-by") lines or "Generated with" lines.
- Never push.
