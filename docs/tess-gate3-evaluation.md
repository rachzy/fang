# TESS Gate 3 evaluation, December 21, 2026

**Release on hold.** Gate 3 passed on the expanded dataset and Gate 2 passed
on recall. Gate 1 requires TESS precision of at least 95% in every seed.
Seed 2 reached 435/459 (94.77%). No release model was trained or published.
The blind sample remains sealed.

## Inputs and checks

- Fang `ec5479e`, schema v7, recipe-v6, grouped SVM calibration and no bagging.
- [Shaula snapshot acbc34e](https://github.com/rachzy/shaula/commit/acbc34e221d6e62a91e84285f608f848e989d087)
  from [PR #48](https://github.com/rachzy/shaula/pull/48). The audit found
  622 distinct confirmed TESS planets and 303 distinct false-positive TOIs,
  excluding 26 false alarms. Gate 3 required 600 and 300 respectively.
- All 4,051 candidate files passed the exclusion check against 604 held-out
  stars. Of 8,352 rows, 185 were unlabelled. Each seed produced one prediction
  per supervised candidate across five star-disjoint outer folds.

## TESS results

Each seed pools the stack predictions for 3,898 candidates, including 622
positives. Precision, recall and counts use the saved mission threshold of
each outer fold. R@P95 separately measures the highest recall at precision
of at least 95% on pooled predictions. It is diagnostic only. The training
precision target remains 96%. All metrics count candidates equally.

| Seed | Precision | Recall | AP | R@P95 | TP | FP |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 95.42% | 67.04% | 92.16% | 69.61% | 417 | 20 |
| 1 | 95.76% | 68.97% | 91.66% | 71.70% | 429 | 19 |
| 2 | 94.77% | 69.94% | 92.42% | 72.83% | 435 | 24 |
| 3 | 96.15% | 68.33% | 92.27% | 73.63% | 425 | 17 |
| Mean | 95.53% | 68.57% | 92.13% | 71.95% | 426.5 | 20 |

Gate 2 required mean R@P95 of at least 65%. The earlier 588-planet sample
reached 70.4%. The expanded sample includes 11 corrected labels and 23 new
confirmations. Original stars alone reached 65.60%, up from about 63.6%.
The population, fold assignments and potentially calibration differ between
evaluations, so the comparison cannot isolate a model effect.

## Before promotion

Seed 2 produced 20 false positives on original stars, three on December
additions and one on the top-up. Across seeds, 147 TESS planets were missed
every time, including 22 of the 26 period aliases. Review Kepler as well.
Its mean precision was 96.01%, but seed 2 reached 341/359 (94.99%).
