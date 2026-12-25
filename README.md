# Fang

A reproducible screening model for transit exoplanet candidates. It validates
processed per-star candidate tables, compares six star-grouped classifiers under
nested cross-validation, trains and ships the best-scoring one, and writes one
consolidated prediction CSV.

> **`potential_probability` is a screening score learned from
> literature-derived labels. It is not scientific confirmation.** A `POTENTIAL`
> flag says the candidate resembles candidates that were later confirmed in the
> training literature; it says nothing about whether the planet exists.

## Install

The project uses [uv](https://docs.astral.sh/uv/), `pyproject.toml`, and a
committed `uv.lock`. It targets CPython 3.14 and supports 3.11 – 3.14.

```bash
uv sync
uv run fang --help
```

Installation and the test suite do not depend on `data/` being populated.

## Data contract

Each file holds the candidates for exactly one star and is named
`<star-name>_<YYYYMMDD>.csv`. Everything before the **final** underscore is the
`star_id`, so star names may contain underscores themselves. An augmented copy
named `<star-name>_inverted_<YYYYMMDD>.csv` shares its star's `star_id`, and
`<star-name>-koi.csv` KOI catalogue files are ignored.

| Rule | Behaviour |
| --- | --- |
| Malformed filename | rejected |
| Two files for one star (or variant) in a dataset | rejected |
| Blank or header-only file | skipped, counted as a star without candidates |
| Unknown column | rejected until the schema is explicitly updated |
| Missing feature column | rejected |
| `candidate_label` / `detection_status` | required for `train`, optional for `predict` |
| Invalid label or status value | rejected |
| `UNKNOWN` label | dropped for `train`, scored for `predict` |
| Duplicate candidate rows in a file | rejected |
| Infinite values | rejected |
| Feature empty across the whole dataset | rejected |
| Missing values (`NaN`) | permitted, imputed inside model folds |

`candidate_label` maps `CONFIRMED → 1` and `FALSE-POSITIVE → 0`. Rows are
weighted so **every star contributes the same total weight to any fit it takes
part in**; the weights are recomputed per fitting subset, so the property also
holds for the accepted-only meta-model fit.

### Feature allowlist

The schema in [`fang/resources/schema.yaml`](fang/resources/schema.yaml)
is versioned and strict: exactly 41 columns reach a model. Everything else in
the CSVs is withheld, for a stated reason:

| Group | Columns | Why |
| --- | --- | --- |
| supervision / metadata | `candidate_label`, `detection_status`, `matched_target`, `matched_period_ratio` | they encode the answer |
| pipeline control | `mes_threshold_used`, `is_provisional_detection`, `secondary_scan_trials` | settings of the detection run, not properties of the candidate |
| stellar context | `semi_major_axis_au`, `orbital_speed_kms`, `insolation_earth`, `equilibrium_temp_k` | built from catalogue stellar parameters; they describe the host, and false-positive stars differ from planet hosts by how targets were chosen |
| non-generalizable epoch | `t0` | an absolute time with no transferable meaning |
| exact aliases | `duration_days`, `scale_skewness`, `scale_kurtosis`, `scale_outlier_resistance`, `snr_per_transit_mean`, `snr_per_transit_std`, `planet_radius_rjup`, `rho_star_transit` | duplicates (up to a unit conversion) of retained features; `rho_star_transit` is carried by `log_rho_ratio` |

Use `fang train --schema path/to/schema.yaml` for a compatible metadata revision.
Training, discovery and prediction allow different versions and excluded columns
when ordered features, supervision, required fields and mission rules match the
installed contract. Prediction validates rows against the model's stored schema.
An explicit prediction schema must still match the model version. Bump
`schema_version` and update the runtime when changing model inputs.

## Commands

```bash
# 1. Check a directory against the contract
uv run fang validate --mode train   --data-dir data/processed/train
uv run fang validate --mode predict --data-dir data/processed/test

# 2. Nested, star-grouped evaluation
uv run fang evaluate --data-dir data/processed/train --output-dir reports/nested-cv

# 3. Train every candidate, ship the best, into an immutable run directory
uv run fang train --data-dir data/processed/train --artifact-dir models

# 4. Score unseen stars
uv run fang predict \
    --model-dir models/<run-id> \
    --data-dir data/processed/test \
    --output predictions.csv
```

`train` runs the nested evaluation first so the saved artifact carries honest
metrics; pass `--skip-evaluation` to skip that during iteration. Both `evaluate`
and `train` accept `--config` and `--schema` to override the packaged YAML.

### Named configs

Named configs ship inside the package under `fang/resources/configs/`, so they are
available wherever `fang` is installed (including installs from git).
`fang configs` lists them, one name per line (`--json` for a JSON array); `default`
is the built-in `fang/resources/config.yaml`. Select one with `--config-name`,
which `train` and `evaluate` accept instead of `--config`:

```bash
uv run fang configs
uv run fang train --data-dir data/processed/train --artifact-dir models --config-name recipe-v3
```

An unknown name fails and lists the available ones.

### Remote and detached training

`train --run-id <id>` names the run directory instead of generating one. The id
must look like a generated one, `<UTC YYYYMMDDTHHMMSSZ>-<lowercase hex>` (for
example `20261030T160000Z-3ca38321`), because the model service only lists runs
named this way. A malformed id, or one whose directory already exists, fails
before any data is loaded; `--overwrite` replaces an existing run.

`train` writes the run into a hidden staging directory and renames it into
place only once every file is written, so a service listing the artifact
directory never sees a half-written run, and a failed or interrupted run
(including `SIGTERM`, e.g. `docker stop`) leaves nothing behind. Any failure
exits with a non-zero status.

`evaluate --output-dir reports/nested-cv` creates a new directory such as
`reports/nested-cv/20260907T143000Z-a1b2c3d4/` for every run. The timestamp is
UTC; the unique suffix separates runs created in the same second. The CLI
prints the actual destination, and existing reports are preserved.

Each run writes `metrics.json`, `model_comparison.csv`,
`fold_average_precision.csv`, `oof_predictions.csv`, `per_star.csv`,
`permutation_importance.csv` and its summary, `provenance.json`, and a `plots/`
directory. `train` nests the same set under `evaluation/` inside its own run
directory.

AP reporting distinguishes **pooled AP** (all outer-fold predictions combined)
from **mean fold AP** (the arithmetic mean of individual outer-fold APs).
`metrics.json` includes `fold_ap_summary` with the mean, sample standard
deviation, and valid/total fold counts; individual APs remain in `fold_metrics`
and are exported with candidate counts in `fold_average_precision.csv`.
`model_comparison.csv` adds `mean_fold_average_precision`,
`std_fold_average_precision`, and `n_valid_ap_folds`. The CLI and
`plots/average_precision.png` show both summaries and individual folds.
Unscorable APs are excluded from the mean and saved as JSON `null` / blank CSV
cells. Each fold retains the configured candidate weighting; folds receive
equal weight in the mean. Model selection continues to use the configured
pooled score.

### Prediction output

The CSV keeps every original candidate column and appends:

`source_file`, `star_id`, `row_index`, `prob_lightgbm`, `prob_catboost`, `prob_extra_trees`,
`prob_svm_rbf`, `prob_logistic_regression`, `prob_stack`,
`potential_probability`, `decision_threshold`, `prediction` (`POTENTIAL` /
`UNLIKELY`), `host_check`, `model_name`, `model_run_id`.

`host_check` is filled for `POTENTIAL` rows only and never changes the prediction:

- `WHICH_STAR`: the same signal is also a TOI on another star of the same TESS pixel, so TESS alone cannot say which star
  dims.
- `CLEAR`: checked, and no such TOI is known. It does not confirm the star.
- `UNCHECKED`: the file has no twin-check columns, or they are blank (all Kepler rows).

Every candidate is scored, so the output is auditable; `model_name` says which
one produced `potential_probability` and the decision.

Rows are ordered by source file then by their position within that file, so the
output is byte-stable across runs.

## Python API

```python
from fang import (
    load_dataset, validate_dataset, evaluate_dataset,
    train_model, load_model, predict_dataset,
)

dataset = load_dataset("data/processed/train", mode="train")
result  = evaluate_dataset(dataset=dataset)
run     = train_model(dataset=dataset)
frame   = predict_dataset(run.bundle, data_dir="data/processed/test")
```

## Modeling

The configured base learners are fitted on every run, together with the L2
logistic-regression **stack**. Each configured base learner is also evaluated on
its own.

**The highest-scoring candidate ships.**
`train` ranks them,
serves the winner from `predict`, and records the full ranking in
`selection.json`. All fitted candidates stay in the bundle, so a run can be
re-examined -- or
the selection revisited -- without refitting.

Selection is configurable under `selection` in the config:

| Key | Default | Meaning |
| --- | --- | --- |
| `strategy` | `best` | `best` picks the top scorer; naming a model (e.g. `stack`) pins it |
| `metric` | `average_precision` | `average_precision`, `recall_at_precision` or `precision` |
| `score_source` | `nested_evaluation` | pooled held-out scores, falling back to cross-fitted training scores when evaluation is skipped |
| `candidates` | configured models plus stack | which configured models may be chosen; ties fall to the first listed |

> **Selection caveat.** The winner is chosen on the configured selection metric.
> The same held-out score is then reported for it, so taking the best of five
> correlated estimates still biases the headline number upward. When the
> winning margin is small relative to the bootstrap intervals -- which it often
> is on a few dozen stars -- the ranking is not stable.

Each base learner gets its own preprocessing, all of it fitted inside the fold
that uses it and persisted with the bundle:

| Learner | Preprocessing |
| --- | --- |
| LightGBM | none — native missing-value handling |
| CatBoost | none — native missing-value handling |
| ExtraTrees | drop fold-local degenerates → median imputation + missing indicators |
| RBF SVM, logistic regression | the above, then robust scaling |

Base learners train on **all** candidates, accepted and rejected. Accepted
candidates receive 5x the within-star weight of other candidates, while every
star still contributes the same total weight. The
meta-model is fitted **only** on accepted candidates' out-of-fold base
probabilities, and only the four probabilities reach it. No automatic class
weighting is used.

### Objective

False positives are treated as the costly error. Pick the threshold with the
greatest recall that keeps precision at or above `objective.min_precision`
(0.95) on cross-fitted training candidates. Ties resolve towards higher
precision, then the higher threshold. If no threshold reaches the floor, the
most precise one is kept and `threshold.json` records `precision_floor_met: false`.
The saved cutoff is the median of that choice over `objective.threshold_resamples`
(default 200) star-bootstrap resamples of the cross-fitted rows: near the top of
the ranking the precision curve rests on a few rows, and a single-sample cutoff
moved with any one of them.

Hyperparameters use `objective.metric`; it and `selection.metric` accept
`average_precision` (default), `recall_at_precision` or `precision`.
`recall_at_precision` is the best recall over all thresholds whose precision
meets `objective.min_precision`; like AP it does not depend on the saved
threshold, and it is 0 when no threshold reaches the floor. It is reported
rather than optimised by default: a single false positive just above the floor,
on a star with few candidates, can move it by more than 0.2.

Thresholds, reported metrics and the tuning score count every candidate once
(`objective.weighted_metrics: false`, the default config): the precision floor is
about flagged candidates being real. With equal-star weights there, a false
positive alone on its star counted as much as six planets. Set it to `true` to
weight metrics like the fits.

### Nested evaluation

Splits are `StratifiedGroupKFold`, grouped by `star_id` and stratified on the
composite of label and acceptance status: five outer folds for honest
reporting, three inner folds for tuning and out-of-fold base probabilities.
Fold counts are reduced only when class/star support demands it, never below
three outer or two inner folds — otherwise the run fails with a diagnostic
naming the thin strata.

The meta-model is cross-fitted as well as the bases, so each evaluation fold
picks its threshold from its own outer-training predictions only, then applies
it to untouched outer-validation stars. Permutation importance is measured
solely on held-out stars and aggregated across folds.

Tuning is conservative and seeded (`seed: 42`), scored by accepted-candidate
average precision: 6 logistic-regression candidates, 24 each for the RBF SVM,
ExtraTrees (500 trees), LightGBM, and CatBoost. The meta-model remains L2, with its `C`
selected from the configured grid using the same grouped inner CV.

## Artifacts

Every training run writes an immutable `models/<run-id>/` directory:

```
model.joblib                    serialized stack + every fitted pipeline
config.resolved.yaml            the configuration exactly as applied
feature_schema.yaml             the feature schema, with its version
selection.json                  the ranking, the winner, and the margin
threshold.json                  saved threshold and each comparator's
training_report.json            cross-fitted metrics and the recall-floor check
tuning.json                     every candidate scored, per learner
training_stars.json             training stars + input file checksums
training_oof_predictions.csv    cross-fitted training predictions
per_star.csv                    per-star breakdown
provenance.json                 run id, seed, git commit, dependency versions
summary.json                    headline numbers
MANIFEST.json                   sha256 of every file above
evaluation/                     nested-CV metrics, OOF predictions,
                                permutation importance, and plots
```

Models trained before the rename (when the import name was `src`) cannot be
loaded and must be retrained.

Bundles are Joblib pickles: load only bundles produced by your own pipeline,
from a location you trust.

## Development

```bash
uv run pytest              # the test suite, no repository data required
uv run ruff check fang
uv run coverage run -m pytest && uv run coverage report
```

A `Makefile` wraps the common commands above; run `make help` for the list.

CSVs under `data/` are local extracts and are not tracked in Git, nor are virtual
environments, caches, generated models, reports, or predictions.

## TO-DO

- **Experiment tracking.** Add a tracker such as [MLflow](https://mlflow.org/) to log each
  `evaluate` and `train` run: the resolved config, the tuning picks, the pooled and per-fold
  metrics, and the run directory as an artifact. A model registry alias (e.g. `production`)
  would then mark which run is served, instead of reading it from report folders. Today
  that history lives in `reports/<timestamp>/` and `models/<run_id>/` (both git-ignored), so
  comparing runs means opening their `metrics.json` files by hand.

## License

See [LICENSE](LICENSE).
