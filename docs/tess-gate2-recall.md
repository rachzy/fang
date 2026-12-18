# TESS recall for gate 2

Status as of 2026-12-18. Companion to [tess-readiness-gate.md](tess-readiness-gate.md), which defines the five
gates Fang must pass before it mines new TESS light curves.

**Gate 2:** mean TESS recall at precision 0.95 (R@P 0.95), over the nested grouped evaluation with at least four
seeds, must reach **0.65**. Today it is **0.635** (seeds 42, 1, 2, 3: 0.601 to 0.668), with recipe-v6 on Shaula
main `e64a296` and schema v7. Gate 1 (TESS precision >= 0.95 at the threshold in every seed) still holds at 0.953
to 0.965.

This document covers what limits recall, what has been tried, and the two experiments proposed next. It changes
no code and records no new training.

## Contents

1. [Definitions](#definitions)
2. [History](#history)
3. [The recall problems](#the-recall-problems)
4. [Proposed next step 1: study the hot-Jupiter-like eclipsing binaries](#proposed-next-step-1-study-the-hot-jupiter-like-eclipsing-binaries)
5. [Proposed next step 2: bagging over star subsets](#proposed-next-step-2-bagging-over-star-subsets)
6. [What else is in flight](#what-else-is-in-flight)
7. [Sources](#sources)

## Definitions

- **R@P 0.95** (`fang.metrics.recall_at_precision`): the highest recall reachable while precision stays >= 0.95,
  read off the precision-recall curve of the pooled held-out TESS rows of one nested evaluation. Gate 2 averages it
  over seeds.
- **Recall at threshold**: recall at the shipped model's own TESS cutoff. recipe-v6 picks that cutoff for
  precision >= **0.96** (`objective.min_precision`), so it sits below R@P 0.95. `per_mission.csv` reports R@P at
  the recipe's own floor (0.96); the gate is at 0.95.
- **AP**: average precision on held-out TESS rows (the tuning and selection metric).
- **MES**: Shaula's multiple-event statistic, the detection signal-to-noise.
- **Alias row**: a detection whose period is a ratio of the planet's (2P, P/2, 3P/5 ...), matched to the planet
  by Shaula's period-only rule.
- **Negatives**: TFOPWG false-positive TOIs (`toi:fp`), false-alarm TOIs (`toi:fa`), and pipeline detections on
  host stars that match no TOI (`unmatched`). Since Shaula PR 46, positives must match the planet's transit times
  as well as its period; rows that fail are UNKNOWN and not trained on.

## History

Each row is a nested evaluation of recipe-v6 (5 outer, 3 inner folds, grouped by star) over seeds 42, 1, 2 and 3,
unless it says otherwise.

| Date | Change | TESS planets | Mean R@P 0.95 (range) | TESS AP | Recall at threshold | TESS precision (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-15 | recipe-v6 baseline, Shaula `b097c01` (gate 1 run) | 487 | 0.631 (0.606-0.643) | 0.881 | 0.554 | 0.959 |
| 2026-12-16 | Miss analysis of those predictions (no retrain) | 487 | 0.631 | | | |
| 2026-12-18 | Seed bagging, 4 members per model | 487 | 0.634 (0.577-0.665) | 0.881 | 0.592 | 0.954 |
| 2026-12-18 | Retrain on epoch-checked labels (Shaula PR 46), schema v7 | 446 | **0.635 (0.601-0.668)** | **0.907** | 0.577 | 0.953 |

Two corrections to earlier numbers:

- The gate 1 note first reported R@P 0.95 as 0.585. That was R@P at 0.96, recipe-v6's own floor. At 0.95 the
  baseline was 0.631, so the gap was 0.019, not 0.065.
- Rescoring old predictions with new labels has been optimistic every time. Dropping the 41 epoch-inconsistent
  positives from the gate 1 predictions gave 0.673; the real retrain gave 0.635.

Per-seed results:

| Seed | Precision | Recall at threshold | R@P 0.95 | R@P 0.96 | AP |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.965 | 0.558 | 0.655 | 0.605 | 0.906 |
| 2 | 0.958 | 0.567 | 0.668 | 0.637 | 0.909 |
| 3 | 0.953 | 0.592 | 0.614 | 0.549 | 0.909 |
| 42 | 0.960 | 0.590 | 0.601 | 0.576 | 0.903 |

(recipe-v6, Shaula `e64a296`, 446 TESS planets.)

## The recall problems

### 1. The gate is decided by one or two rows

In every seed, precision sits at 0.945 to 0.958 between recall 0.60 and 0.65. At 446 planets, recall 0.65 is
about 290 true flags, so 0.95 precision allows about 15 false ones; one more or one fewer negative above the
cutoff moves a seed by about 0.03. The seed spread (0.601 to 0.668) is four times the remaining gap (0.015).

Consequences:

- A pass at 0.651 would mean little. A star-bootstrap CI on the mean, or more seeds (8) or repeated outer
  splits, would make the result trustworthy.
- Any change that only moves the threshold looks like a recall gain but is not a ranking gain (see seed bagging).
- Gate 1's margin is also thin: the worst seed is 1 to 3 false flags from 0.95.

### 2. The 15 negatives that block recall 0.65

At the mean score where recall reaches 0.65 (about 0.80), 15 TESS negatives score above it
(`epoch-check-v7-20261218/top_tess_negatives.txt`, scores averaged over seeds):

| Star | Matched TOI | Source | TFOPWG subtype | Period (d) | MES | Radius (R⊕) | Mean score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TIC376981340 | TOI-4528.01 | toi:fa | | 4.025 | 80.9 | 11.7 | 0.978 |
| TIC99330090 | TOI-3883.01 | toi:fp | EB | 7.008 | 108.6 | 13.0 | 0.970 |
| TIC219338557 | TOI-133.01 | toi:fp | EB | 8.200 | 23.5 | 2.0 | 0.967 |
| TIC193628179 | TOI-5198.01 | toi:fp | EB | 3.262 | 77.1 | 14.1 | 0.963 |
| TIC261135533 | | unmatched | | 14.487 | 15.9 | 1.6 | 0.935 |
| TIC39516274 | | unmatched | | 14.216 | 9.7 | 1.5 | 0.926 |
| TIC399144800 | TOI-1213.01 | toi:fp | EB | 27.215 | 47.2 | 7.1 | 0.910 |
| TIC101395259 | TOI-623.01 | toi:fp | EB | 7.575 | 139.0 | 12.6 | 0.909 |
| TIC61117473 | TOI-3122.01 | toi:fp | EB | 6.184 | 41.6 | 13.8 | 0.899 |
| TIC251848941 | | unmatched | | 1.915 | 12.9 | 1.4 | 0.897 |
| TIC16187321 | TOI-3542.01 | toi:fp | EB | 4.202 | 56.6 | 15.0 | 0.882 |
| TIC348755723 | TOI-633.01 | toi:fp | NEB | 4.506 | 13.7 | 5.3 | 0.853 |
| TIC240968774 | | unmatched | | 3.154 | 9.7 | 1.3 | 0.841 |
| TIC269238073 | TOI-1520.01 | toi:fp | NEB | 6.146 | 17.3 | 4.8 | 0.841 |
| TIC67926921 | TOI-1712.01 | toi:fp | EB | 3.566 | 79.3 | 20.7 | 0.813 |

- **10 eclipsing-binary TOIs** (8 EB, 2 nearby EB). Six of them (TOI-3883, 5198, 623, 3122, 3542, 1712) are deep,
  short-period, 12.6 to 20.7 R⊕ signals: hot-Jupiter look-alikes, the same hard case that dominated Kepler FPs
  (SS-flagged KOI EBs). A radius cap is not an option: real hot Jupiters reach 15 to 22 R⊕.
- **4 unmatched detections** on planet hosts, all small (1.3 to 1.6 R⊕). One, TIC251848941 at 1.915 d, is
  **TOI-178 b**, a confirmed planet. The others may be undiscovered planets or aliases.
- **1 false alarm** (TOI-4528.01), the top-scoring negative, 11.7 R⊕ at MES 81.

### 3. Label noise in the negatives: 11 archive-confirmed planets

Checking TESS negatives against the NASA Exoplanet Archive's confirmed planets
(`epoch-check-v7-20261218/archive_planet_negatives.csv`) finds 11 `unmatched` rows that sit on the period of a
confirmed planet the TOI table never dispositioned: Kepler-65 b, K2-155 b, K2-117 c, TOI-431 c, HD 63433 d,
K2-133 c, TOI-178 b, HIP 29442 c and d, TOI-1839 c, K2-138 c. Six more matches are `inverted` rows (detections on
the flipped light curve), which are not planet signals and stay negative.

This is the same lesson as gate 4, where two "false flags" were published planets (TOI-5799 c, NGTS-35 b): label
unmatched detections against the archive, not only the TOI table. The fix is appended to the Shaula brief
`shaula-prompts/tess-label-epoch-check-20261218.md` and repeated in the gate 3 brief. Only TOI-178 b is among the
15 blockers, so the direct effect on gate 2 is about one row per seed; the larger value is cleaner training
labels.

Caveat: auditing only high-scoring negatives is one-sided and can only raise precision. Each label rule should be
applied to every row, including low-scoring positives, and the label set fixed before the run that decides
gate 2.

### 4. Positives Fang never catches

From the gate 1 predictions (487 planets, 4 seeds, `tess-recall-misses-20261216/`): 221 planets were flagged in
all four seeds, 97 in one to three, **169 in none**. The 169 split into:

| Class | Planets | What it is |
| --- | --- | --- |
| Alias rows | 41 | Shaula's period is 2P, P/2, 3P/5 ... of the TOI's, and it is the star's only detection of that planet. 1 of 44 ever flagged (Kepler: 1 of 18) |
| MES < 10 | 29 | Too weak; the features are noise-dominated |
| MES 10-20 | 58 | Medium signals: the population the gate 3 pull targets |
| MES >= 20, EB-like | 41 | Strong signals that look like EBs: secondary at any phase (SNR 3.9 vs 2.8 for caught planets), V-shape 0.50 vs 0.30, `log_rho_ratio` 0.35 vs 0.14, lower CROWDSAP, larger centroid shift |

What happened to each class since:

- **Aliases.** Half of the alias rows did not line up with the planet's transit times. Shaula PR 46's epoch check
  moved 41 TESS positives (mostly aliases) to UNKNOWN. That removed label noise but not the loss: those planets
  are still detected only at the wrong period. Recovering the true period in Shaula would add positives without
  new stars. Excluding aliases on the old labels gave R@P 0.688.
- **Low and medium MES.** Excluding MES < 10 as well gave 0.731 on the old labels. These need more training
  examples of the same kind, which the gate 3 pull supplies (MES 10 to 30, 1 to 6 R⊕).
- **EB-like planets.** The mirror image of problem 2: real planets whose features look like EBs. Any feature that
  separates hot-Jupiter-like EBs from planets must be checked against these too (next step 1).

### 5. Seed bagging did not help

Seed bagging (`bagging.n_members: 4`, each member a full stack with its own seed, scores averaged, thresholds on
the averaged cross-fitted scores) was evaluated over the same four outer seeds:

| | recipe-v6 | Seed-bagged x4 |
| --- | --- | --- |
| TESS R@P 0.95 mean (min) | 0.631 (0.606) | 0.634 (0.577) |
| TESS AP | 0.881 | 0.881 |
| TESS recall at threshold | 0.554 | 0.592 |
| TESS precision mean (min) | 0.960 (0.959) | 0.957 (0.954) |
| Kepler precision min | 0.958 | 0.952 |

Recall at the threshold rose only because the threshold moved; precision fell and the ranking (AP, R@P) did not
change. Not shipped. The code is commit `81e9aee` on the unpushed branch `claude/project-thread-lyz0if`
(patch in project files `fang-patches/seed-bagging/`).

The earlier estimate that bagging would reach **0.684** came from averaging the four seeds' out-of-fold scores.
Those seeds split stars into different outer folds, so each row's four scores came from models trained on
**different subsets of stars**, which is not what seed bagging varies. That is why next step 2 tests subset
bagging directly.

## Proposed next step 1: study the hot-Jupiter-like eclipsing binaries

**Recommended first.** Ten of the 15 blocking negatives are EB TOIs, six of them deep hot-Jupiter look-alikes.
Finding what sets them apart gives Shaula its next feature, which is the lever that can move ranking (AP and
R@P), not just the threshold.

**Question.** Which measurable property separates the high-scoring EB and NEB TOIs from confirmed TESS planets of
similar depth, period and MES, and is it already in Shaula's data or does it need a new measurement?

**Data (no training).** The 4-seed out-of-fold predictions of the 2026-12-18 retrain
(`fang-reports/epoch-check-v7-20261218/`), joined to Shaula's store at `e64a296`.

**Method.**

1. Build the two groups. Impostors: the 10 EB/NEB TOIs above the recall-0.65 cutoff, widened to every `toi:fp`
   EB/NEB TOI with mean score >= 0.5 for more statistics. Controls: confirmed TESS planets matched on depth (or
   radius), period and MES; separately, the 41 EB-like missed planets from problem 4.
2. Compare every column Shaula writes, including the ones schema v5 to v7 withhold from the model: secondary
   depth and SNR at any phase, `secondary_depth_limit_ratio` and `secondary_depth_upper_3sigma`, odd/even depth,
   V-shape, ingress/egress asymmetry, `log_rho_ratio`, ellipsoidal, beaming and reflection amplitudes,
   `centroid_shift_sigma`, `centroid_offset_arcsec`, CROWDSAP, neighbour depth and separation, `fp_subtype`
   strength. Use per-feature effect sizes and the model's own SHAP or permutation importance on these rows.
3. Look at each impostor by hand: why TFOPWG called it an EB (ExoFOP notes, radial velocities, a secondary seen
   at higher cadence, a resolved neighbour). Many TOIs are ruled out with data Shaula does not use, such as
   spectroscopy or ground-based seeing-limited photometry; those cannot be fixed with a light-curve feature and
   should be named as such.
4. For each candidate signal, check that it does **not** also fire on the confirmed hot Jupiters and the 41
   EB-like missed planets, since a feature that removes both would trade recall for precision.

**Output.** A short report in `fang-reports/` and, if a signal is found, a markdown brief in
`shaula-prompts/` asking Shaula's agent to compute it (derived features are Shaula's job, not Fang's). Possible
outcomes include a higher-cadence secondary search (TESS 2-minute or 200-second FFI data instead of the long
cadence rebin), a stellar-density check against Gaia or TIC stellar parameters, or the conclusion that these are
only separable with follow-up data, in which case gate 2 has to come from recall rather than from fewer
impostors.

**Cost.** Analysis only, a few hours; no training run.

## Proposed next step 2: bagging over star subsets

**Question.** Does averaging stacks trained on different subsets of stars improve TESS ranking enough to reach
R@P 0.95 >= 0.65, as the 0.684 estimate suggests, or was that estimate an artefact?

**Why it might work.** Seed bagging failed because LightGBM, CatBoost and ExtraTrees vary little with the seed
alone at this data size. Training on different star subsets changes which hard cases each member sees, which
is the variation the 0.684 estimate averaged over. A few rows decide the gate, so lowering the variance of their
scores is exactly what could help.

**Why it might not.** Each member sees fewer stars (for example 80% of the training fold), so it is individually
weaker; the estimate also averaged four full-data models. Rows near the cutoff may be hard in every subset.

**Design.**

- Extend the seed-bagging code (`81e9aee`) with a star-subset option, for example
  `bagging.star_fraction: 0.8` (or a star bootstrap), sampling stars within each fit with the member's seed.
  Every member stays a full recipe-v6 stack with star-balanced weights recomputed per subset.
- Thresholds from the averaged cross-fitted scores, as in seed bagging.
- Nested evaluation, 4 members, outer seeds 42, 1, 2, 3, on Shaula `e64a296`; compare with the 0.635 baseline on
  the same data.
- Pass: mean TESS R@P 0.95 >= 0.65 **and** TESS AP above 0.907 (a ranking gain, not a threshold shift) **and**
  gate 1 still holds in every seed; Kepler precision reported alongside.

**Cost.** About 3 hours of cloud compute. Code changes stay on a branch until the result is in; nothing ships
without Henrique's OK.

## What else is in flight

- **Gate 3 targeted pull** (Shaula, running): more MES 10 to 30 small and mid planets, hot-Jupiter-like and
  V-shaped EB plus NEB false-positive TOIs, and the 11 archive relabels. It should help gate 2 indirectly once
  Fang retrains, but it also changes the population gate 2 is measured on (harder rows), so R@P may drop even if
  the model improves. Decide whether gate 2 is judged before or after the gate 3 data lands.
- **Measurement questions** (see the readiness gate doc): whether gate 2 should use recall at the shipped
  threshold rather than a curve point that never ships, and whether to require a CI or more seeds.

## Sources

Reports live in the project's shared files, not in this repository:

- `fang-reports/tess-recall-misses-20261216/`: miss analysis per fold, per planet and per class
  (`README.md`, `tess_planets_by_seed.csv`, `scripts/`).
- `fang-reports/seed-bagging-20261218/`: seed-bagging comparison (`comparison.txt`).
- `fang-reports/epoch-check-v7-20261218/`: retrain on epoch-checked labels (`comparison.txt`,
  `top_tess_negatives.txt`, `archive_planet_negatives.csv`).
- `shaula-prompts/tess-label-epoch-check-20261218.md`, `shaula-prompts/tess-gate3-targeted-pull-20261218.md`.
- [Fang PR 10](https://github.com/rachzy/fang/pull/10) (schema v7),
  [Shaula PR 46](https://github.com/rachzy/shaula/pull/46) (epoch check).
