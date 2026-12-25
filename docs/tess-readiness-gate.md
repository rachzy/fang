# TESS readiness gate

Exported 2026-12-18 from the project's living Claude Doc (TESS readiness gate); that doc stays the working copy.
Paths such as `fang-reports/`, `shaula-prompts/` and `/mnt/project-files/` refer to the project's shared files,
not to this repository. Recall work for gate 2 is detailed in [tess-gate2-recall.md](tess-gate2-recall.md).

## Why a gate

Fang ships to TESS discovery work only when it passes all five gates below. The end goal is Shaula plus Fang scoring new light curves as people send them in, and flagging candidates worth follow-up. A flagged candidate that turns out to be an eclipsing binary costs a follow-up night and trust, so false positives stay the expensive error: precision is the hard floor and recall is what we grow.

The gates test three things in turn: that the cross-validated numbers are good and stable (gates 1 and 2), that they rest on enough data to mean something (gate 3), and that they hold on data the model has never seen, first TESS objects dispositioned after the data freeze (gate 4), then ground-based Exoplanet Watch light curves (gate 5).

## How the pieces fit

Two repositories do the work, and this doc is the single place that tracks their joint readiness.

- **Shaula** ([rachzy/shaula](https://github.com/rachzy/shaula)) downloads light curves (TESS and Kepler from MAST), searches for transits, measures features and labels each detection. Its training data lives in git as Parquet under `data/store/` (main is at `e64a296` as of this update).
- **Fang** ([rachzy/fang](https://github.com/rachzy/fang)) trains the classifier on Shaula’s per-star CSVs, made with `uv run shaula-data unpack` and copied flat into one folder. The shipped recipe is `recipe-v6`: a logistic-regression stack over LightGBM, CatBoost and ExtraTrees, with one model for Kepler and TESS and a per-mission threshold. The threshold is the highest-recall cutoff that keeps precision at least 0.96 on cross-fitted training rows. Fang’s schema is v7 on main ([fang PR 10](https://github.com/rachzy/fang/pull/10)).
- **Labels.** A positive is a detection whose period and, since [Shaula PR 46](https://github.com/rachzy/shaula/pull/46), transit times match a confirmed planet. Negatives are TFOPWG false-positive TOIs (FP), false-alarm TOIs (FA) and pipeline detections on host stars that match no TOI (“unmatched”). Rows marked UNKNOWN are not trained on.
- **Metrics.** R@P 0.95 is the highest recall reachable while precision stays at least 0.95 on the pooled held-out TESS rows. “Recall at threshold” is recall at the shipped model’s own cutoff. AP is average precision.

## The five gates

All numbers are for TESS rows of the nested grouped evaluation (5 outer, 3 inner folds, split by star), at the shipped model's TESS threshold, unless a gate says otherwise.

| Gate | Measure | Pass when | Why this level |
| --- | --- | --- | --- |
| 1. Precision holds | TESS precision at the threshold | ≥ 0.95 in every seed, over at least 4 seeds | A mean can hide one seed at 0.93; the floor must hold every time |
| 2. Recall grows | Mean TESS recall at precision 0.95 (R@P 0.95) over the same seeds | ≥ 0.65 | Set 2026-12-15 to ask for a real gain without being out of reach; Henrique kept it at 0.95 on 2026-12-18 |
| 3. Enough data | Labelled TESS rows in training | ≥ 600 confirmed planets and ≥ 300 confirmed false-positive TOIs | At that size one false alarm moves precision by under half a point |
| 4. Blind TOI test | Precision on decided TOIs on a sealed set of stars Fang has never seen, scored once by the shipped model; TOIs dispositioned after the freeze are logged alongside | ≥ 0.95 on at least 50 flagged candidates | Proves it works on stars it has never seen, with no tuning on them |
| 5. Exoplanet Watch transfer | Recovery of known planets from Exoplanet Watch light curves | ≥ 0.75 of 121 never-trained planets flagged from their ground nights, and ≤ 0.10 of 427 noise-only nights flagged (frozen 2026-12-18) | Fang's features come from multi-transit space photometry; ground curves are often one transit per night |

Gates 1 to 4 decide whether Fang is ready to mine TESS. Gate 5 decides whether it can also mine [Exoplanet Watch](https://epw.ipac.caltech.edu/) data, and is checked before any mining there.

## Where Fang stands today

Gates 1 to 3 pass and gate 4 has a first fresh tranche; gate 5 is open. On Shaula PR 49 data (904 TESS planets, 2026-12-22), recipe-v6 over seeds 42, 1, 2 and 3 holds TESS precision 0.9517 to 0.9559 and mean R@P 0.95 of 0.715 ([diverse600 evaluation](#update-2026-12-22-shaula-pr-49-and-release-candidate)). The release candidate trained on that data scored 14 of 14 on never-seen blind stars with no false flags, but on 14 flags, not the 50 the gate asks for; Henrique accepted it on 2026-12-22. Gate 5 has a frozen test set and Shaula's ground mode on main, but no Fang ground model: the release candidate recovers 0 of 35 ground planets. Earlier numbers below are from 2026-12-18 unless dated.

| Gate | Today | Gap and next step |
| --- | --- | --- |
| 1. Precision holds | Passing. TESS precision 0.953 to 0.965 in all four seeds after the epoch check (0.959 to 0.962 when it first passed on 2026-12-15) | None, but the margin is only 1 to 3 false flags per seed |
| 2. Recall grows | Open. Mean R@P 0.95 is 0.635 (0.601 to 0.668). TESS AP 0.907, recall at threshold 0.577 | +0.015. Next: Shaula relabels 11 archive-confirmed planets, then retrain on the gate 3 data |
| 3. Enough data | Open, pull running. 446 TESS planets on 394 stars, 269 FP TOIs, 26 FA TOIs | About +154 planets and +31 FP TOIs, from the targeted pull |
| 4. Blind TOI test | Passed 2026-12-16 for the older model (0.958 on 142 flags). Release candidate on fresh tranche 1 (2026-12-22): 14 of 14 never-seen flags correct, recall 0.824 | Accepted by Henrique on 14 flags; more tranches from the ranked pool would reach the 50-flag rule |
| 5. Exoplanet Watch | Open. Test set frozen (121 targets, 822 nights, 427 noise nights), up to 2 hosts excluded as seen (2026-12-23). Shaula ground mode on main. Smoke test: release candidate recovers 0 of 35 | Ground-like training rows, a Fang ground model with a nested go/no-go, then one scoring |

False-alarm TOIs (TFOPWG "FA", instrumental signals) count as negatives in training but not toward the 300 false-positive TOIs, which are astrophysical impostors such as eclipsing binaries.

## Gate 2: recall work so far

Gate 2 stands at 0.635 against 0.65, and one or two rows per seed decide the rest. Each step below is a nested evaluation of recipe-v6 over seeds 42, 1, 2 and 3 unless it says otherwise.

| Date | Change | Mean TESS R@P 0.95 | Outcome |
| --- | --- | --- | --- |
| 2026-12-18 | Retrain on Shaula PR 46 epoch-checked labels, fang schema v7 | 0.635 (0.601 to 0.668) | AP 0.881 to 0.907, recall at threshold 0.554 to 0.577. Gate still missed |
| 2026-12-18 | Seed bagging, 4 members per model | 0.634 | No gain, precision fell 0.960 to 0.957. Not shipped; unpushed fang branch `claude/project-thread-lyz0if` |
| 2026-12-16 | Miss analysis of the gate 1 predictions (no retrain) | 0.631 | 169 of 487 planets never caught in any seed: 41 alias rows, 29 with MES under 10, 58 with MES 10 to 20, 41 EB-like with MES 20 or more |
| 2026-12-15 | recipe-v6 baseline on Shaula `b097c01` | 0.631 (0.606 to 0.643) | First reported as 0.585, which was R@P at 0.96 (recipe-v6’s own precision target), not 0.95 |

**Why it stalls.** In every seed, precision sits at 0.945 to 0.958 between recall 0.60 and 0.65. Fifteen negatives score above that band: 10 eclipsing-binary TOIs that look like hot Jupiters, 4 unmatched detections on planet hosts and 1 false alarm. One of the unmatched four is TOI-178 b, a confirmed planet.

**Pending relabel.** 11 TESS rows labelled negative sit on the period of a planet the NASA Exoplanet Archive confirms but the TOI table never dispositioned. The fix, labelling unmatched rows against the archive’s confirmed planets too, is appended to the Shaula brief `shaula-prompts/tess-label-epoch-check-20261218.md` and repeated in the gate 3 brief. Rescoring old predictions with new labels has been optimistic: it estimated 0.673 for the epoch check, and the real retrain gave 0.635.

Reports are in `/mnt/project-files/fang-reports/`: `tess-recall-misses-20261216/`, `seed-bagging-20261218/` and `epoch-check-v7-20261218/`.

## Gate 3: the targeted pull

Gate 3 needs about 154 more TESS planets and 31 more FP TOIs, and a targeted Shaula pull started on 2026-12-18 to supply them. Shaula main `e64a296` holds 446 confirmed TESS planet rows on 394 stars (the epoch check moved 41 to UNKNOWN, down from 487), 269 FP TOIs and 26 FA TOIs.

The pull aims at the rows that limit recall, because random TOI sampling mostly adds deep hot Jupiters Fang already catches. The brief is `/mnt/project-files/shaula-prompts/tess-gate3-targeted-pull-20261218.md`:

- **Planets** with MES 10 to 30, mostly 1 to 6 Earth radii, a clean single period with at least 3 transits, plus 15 to 20 confirmed planets that look like EBs. At most about 10% easy hot Jupiters, and none with MES under 10.
- **False positives** that look like hot Jupiters: V-shaped eclipsing binaries and nearby EBs.
- **Relabels:** the 11 archive-confirmed planets above.

The brief describes star profiles with examples, never star lists. Shaula’s own agent picks stars with its `star-finder` skill and shows Henrique its picks before the long download. The sealed gate 4 blind stars are refused by Shaula’s held-out guard on main ([Shaula PR 45](https://github.com/rachzy/shaula/pull/45)). The gate 5 test hosts are not yet held out on main; see open questions.

## Gate 4: blind TOI test

The blind test scores a sealed set of 450 TESS stars that Fang has never seen, once, with the shipped recipe-v6 model. Waiting only for TOIs dispositioned after the data freeze would take months: Shaula last fetched the TOI table on 2026-12-13 to 15, and only 36 decided TOIs on unseen stars have any catalog update since 2026-11-01.

**What the TOI catalog holds today** (NASA Exoplanet Archive, fetched 2026-12-15): 8,183 TOIs on 7,841 stars. Removing the 846 stars Shaula has already used leaves 1,928 decided TOIs (889 planets, 1,039 false positives or false alarms) and 5,314 open candidates (PC or APC).

**Two parts:**

1. **Retrospective blind set, now.** 450 stars drawn with Shaula's own sampling rules (seed 20261215): 200 planet hosts and 250 stars whose only TOIs are false positives, in about the pool's ratio. They hold 214 confirmed planet TOIs, 249 FP, 4 FA and 10 open TOIs. At today's recall that should give about 100 flagged rows, twice the 50 the gate needs.
2. **Prospective log, ongoing.** Keep today's TOI snapshot. Each month, diff the catalog against it; open TOIs that get a CP, KP, FP or FA disposition join a running prospective set, scored by the model that shipped before their disposition. This is the strict version of the gate and accumulates slowly.

**Scoring steps:**

1. Shaula extracts the 450 stars like a training pull, into a blind-only folder that never enters Fang's training data (brief). Done: the extracted files live on Shaula branch blind/tess-blind-20261215 (never merged to main), packed as Parquet by Shaula draft PR 44.
2. Train recipe-v6 on Shaula main b097c01.
3. `fang predict` over the blind files, then `grade_blind.py`. Pass: precision of at least 0.95 on at least 50 flagged labelled rows. Rows are labelled the same way as in training, so pipeline detections with no TOI match count as negatives.
4. The set is used once. If it fails, the next attempt needs a fresh blind sample.

Sealed files, with hashes in MANIFEST.json: `/mnt/project-files/blind-test/tess-blind-20261215/` (target list, per-star TOI tables, catalog snapshot, sampling and grading scripts).

**Result (scored once, 2026-12-16).** Model 20261215T231747Z-41d0bc89 (recipe-v6, TESS threshold 0.893) on 443 graded stars, 1,060 labelled rows:

| Labels | Flagged | False flags | Precision | Recall | 95% CI on precision (star bootstrap) |
| --- | --- | --- | --- | --- | --- |
| TOI table, as pre-registered | 142 | 8 | 0.944 | 0.670 | 0.903 to 0.978 |
| TOI-matched rows only | 140 | 6 | 0.957 | 0.670 |  |
| Corrected against the NASA Exoplanet Archive | 142 | 6 | 0.958 | 0.673 | 0.921 to 0.986 |

Two of the eight false flags are published planets the TOI table lacks: TIC 328081248 at 14.010 d is TOI-5799 c, and TIC 333736132 at 25.241 d is NGTS-35 b (its TOI lists a 732 d alias). The other six are TFOPWG false-positive TOIs (TOI-1253.01, 5296.01, 6343.01, 393.01, 1521.01, 3181.01). Recall on unseen stars, 0.67, is above the cross-validated 0.555. Files: `/mnt/project-files/fang-reports/blind-20261215/`.

## Gate 5: Exoplanet Watch

Exoplanet Watch (EPW) can test whether Fang transfers to ground-based photometry, but it cannot supply new planets to mine. Gate 5 is therefore recovery at the known ephemeris: pass if Fang flags at least 75% of 121 never-trained targets and at most 10% of 427 noise-only nights. Full detail is in [Gate 5 groundwork: Exoplanet Watch](https://claude.ai/artifact/9c9aAA2KShgF56RK4eNwMN).

**What EPW holds** (downloaded 2026-12-18):

- **382 targets, all already-confirmed planets**, mostly hot Jupiters: 91 WASP, 77 Kepler, 48 HAT-P, 40 TOI, 38 K2, 16 HATS, 13 KELT and others. Median period 3.1 d, median depth 12 ppt.
- **7,241 reductions:** 4,314 ground nights from AAVSO observers and 2,927 EPW reductions of TESS data. The TESS ones add nothing Shaula can’t get from MAST and are left out.
- **Nights:** median 3.8 h long, 3-minute cadence, 14 ppt scatter per point (about 4.6 ppt in 30-minute bins), red noise 1.36 times white. 62% cover the whole transit with baseline on both sides; 32% also reach expected SNR 7.1.
- **Observers point at predicted transits of known planets.** So there are no unknown stars, no random nights and no false-positive targets.
- **Access:** no API and no login. One catalogue JSON (`results/datasets/exoplanet_watch_results.json`) plus one JSON per night at `results/datasets/<target>/data_<id>_<target>.json`, with columns `BJD_TDB`, `RNFLUX`, `ERROR` and `AIRMASS`. The cloud environment allows `epw.ipac.caltech.edu`.

**Why the normal pipeline fails on it.** In a pilot, Shaula’s blind search on 30 nights of WASP-2 b found half the true period (1.076 d instead of 2.152 d), and on 3 nights of WASP-11 b it found nothing. Nights sit on predicted transits, so P, P/2 and P/3 fit equally well. Four-hour nights never see phase 0.5, so secondary, odd/even, phase-curve, centroid and crowding features come out empty. Shaula’s MES and CDPP noise model needs hours of out-of-transit data and returns NaN. Fang has never trained on rows with that NaN pattern.

**The frozen test set** (`/mnt/project-files/epw-gate5/test-set-20261218/`, hashes in `MANIFEST.json`). EPW hosts were matched to TIC and KIC IDs through the Exoplanet Archive and checked against the 1,799 stars in Shaula’s store at `e64a296`:

| Fang status | Targets | With a qualifying night | Qualifying nights | Noise-only nights |
| --- | --- | --- | --- | --- |
| Never seen | 238 | 93 | 552 | 312 |
| In the sealed gate 4 blind set | 50 | 28 | 270 | 115 |
| In Fang’s training data (excluded) | 87 | 35 | 148 | 115 |

The 121 recovery targets are the never-seen and blind-set rows. A night qualifies if it covers at least 90% of the transit duration with 5 or more points on each side, and its expected SNR is at least 7.1. Expected SNR is the catalogue depth over the night’s depth error, after a per-night baseline fit, scaled up for red noise; it never uses Fang. Fully covered nights with expected SNR under 3 are the noise-only nights. Each recovery target is scored once, with its qualifying nights stitched and measured at the catalogue ephemeris; each noise night is scored alone.

**Why 0.75.** It sits above Fang’s 0.67 recall on the gate 4 blind stars, which is fair for deep hot Jupiters on nights chosen to be detectable, and below 1.0 because the EB features are lost. One miss moves recovery by 0.8 points. Shaula’s own MES reaches 7.1 on 87% of the never-seen and 93% of the blind-set targets, which caps what any model can recover.

**What is built.** Shaula branch `claude/epw-ground-mode` (pushed, from main `e64a296`) holds four commits: `2561f83` measures a candidate at a fixed period, t0 and duration; `57d0be9` adds `shaula/ground.py` with per-night baselines (zero point, slope, airmass), the `shaula-extract-epw` CLI, `python -m shaula.scripts.fetch_epw` and one-event-per-night detection statistics; `e925f33` is the night rule above; `d8fbd43` adds the 154 never-seen EPW hosts to `data/targets/holdout_stars.csv` as set `epw-gate5-20261218`. It ran on all 4,290 real ground nights with no errors and wrote 698 rows.

**The review.** Shaula’s own agent reviewed the branch as [Shaula PR 47](https://github.com/rachzy/shaula/pull/47), aimed at main; Henrique first closed it, then reopened and merged it on 2026-12-18 (21:23 UTC), so ground mode and the 154-host holdout are on Shaula main. The reviewer kept the four commits and added `0dd6676` on branch `claude/project-thread-itb331`:

- **Depth was badly underestimated on short nights.** With 29.4-minute bins, the out-of-transit baseline included the transit. A synthetic 2.4 h transit read 93% of its depth on 3.8 h nights, 53% on 3.6 h and 7% on 3.4 h. HAT-P-37 b read 11.6 ppt against a catalogue 18.7 ppt, and 19.1 ppt after the fix. Ground rows now take depth, depth stability and odd/even ratio from each night at its own cadence.
- **Autocorrelation lags beyond half a night are now empty,** since on stitched nights they paired points from different nights.
- **The frozen test set still stands:** `nights.csv` comes out byte-identical. All Shaula tests pass, and on 5 real targets (690 nights) catalogue ephemerides were within 2 to 4 minutes of the observed transits.

**Still to do.** (1) Shaula builds ground-like training rows: TESS training light curves cut to 4-hour windows around each transit, with ground scatter and red noise drawn from the EPW nights, FPs treated the same at their own ephemerides. This needs MAST and runs after the gate 3 pull. (2) Fang adds a `recipe-ground` config, a `GROUND` mission or a separate bundle, and a nested evaluation on those rows as a cheap go/no-go. (3) Score gate 5 once and record it here.

**Limits.** This tests transfer to ground photometry for big planets only, with no small planets and no impostors. Passing shows Fang can vet ground follow-up of a known candidate, not that it can find new planets in EPW.

## Next steps

- [x] Gate 4: extract the 450 blind stars, train recipe-v6, score and grade once (passed 2026-12-16)
- [x] Gate 2: epoch check in Shaula (PR 46) and schema v7 in Fang (PR 10), retrained over 4 seeds
- [x] Gate 5: freeze the test set and build Shaula’s ground mode on a branch, reviewed by Shaula’s agent
- [ ] Shaula: relabel the 11 archive-confirmed TESS rows, then Fang retrains recipe-v6 over 4 seeds
- [ ] Shaula: finish the targeted gate 3 pull (running), then Fang re-checks gates 1 to 3 on the new data
- [ ] Henrique: decide whether the 154 EPW test hosts must be held out on Shaula main before the gate 3 pull packs its data
- [ ] Henrique: pick which Shaula branch carries ground mode forward (`claude/epw-ground-mode`, or `claude/project-thread-itb331` with the depth fix)
- [ ] Shaula: ground-like TESS training rows (after gate 3, needs MAST)
- [ ] Fang: `recipe-ground` and its nested go/no-go (needs Henrique’s OK to train), then score gate 5 once
- [ ] Gate 4 prospective log: each month, diff the TOI table against `toi_snapshot_20261215.csv` (no run recorded yet)

## Possible issues and open questions

The biggest risks are that gate 2 is decided by noise, that labels keep shifting under the gates, and that every gate measures precision at a planet rate far higher than real mining will see. Each point below names what would settle it.

### Measurement

- **Gate 2 sits inside its own noise.** The seed spread (0.601 to 0.668) is four times the remaining gap, and one or two rows move a seed by 0.03. A pass at 0.651 would mean little. Report a star-bootstrap CI for the mean, or require the pass over more seeds (8) or repeated outer splits.
- **Gate 2 measures a curve point that never ships.** R@P 0.95 is read off the pooled held-out curve, but the shipped threshold targets 0.96 and gives recall 0.577. Should gate 2 use recall at the shipped threshold, or should the threshold target change?
- **Gate 1’s margin is thin.** After the epoch check, the worst seed is at 0.953, 1 to 3 false flags from failing. Any gate 2 gain that moves the threshold down can break gate 1, as seed bagging showed (0.960 to 0.957).
- **Kepler is not gated but ships in the same model.** Kepler precision for seed 2 fell to 0.946 after the epoch check. Is a Kepler regression acceptable when the gates pass?
- **The cross-validation data has been reused many times.** Recipes v3 to v6, threshold rules, seeds and feature groups were all chosen on the same nested CV, so its estimates lean optimistic. Gate 4 is the only clean check, and it is used up.
- **Deployment prevalence is much lower than in training.** Training has about 446 planets to about 295 TOI negatives, plus unmatched detections. Mining raw TESS light curves will see far more systematics, EBs and junk per real planet, and precision falls as prevalence falls even if the model is unchanged. Gate 4 used vetted TOIs, so it shares this blind spot. Estimate the expected precision at a realistic planet rate, or add a check on unvetted detections before mining.

### Labels and data

- **Labels keep moving under the gates.** The epoch check moved 41 TESS rows, and 11 more relabels are pending. Each fix is right, but auditing only the top-scoring negatives is one-sided: it can only raise precision. Apply each label rule to every row, including low-scoring positives, and fix the label set before the run that decides gate 2.
- **Unmatched detections are weak negatives.** Detections on host stars with no TOI match count as false positives, and both TOI-178 b and the two gate 4 flags were real planets. The archive check should cover these, but other unmatched rows may be undiscovered planets or aliases of known ones.
- **Gate 3 changes the population gate 2 is measured on.** The targeted pull adds harder rows (MES 10 to 30, EB-like FPs), so R@P may drop even if the model improves. Decide now whether gate 2 is judged before or after the gate 3 data lands.
- **Aliases are lost at the source.** 41 planets detected only at an alias were never caught, and the epoch check moved many to UNKNOWN rather than fixing their period. Recovering the true period in Shaula would add positives without new stars.
- **Gate 4 cannot be repeated cheaply.** It passed for model `20261215T231747Z-41d0bc89`; the model that finally ships will be retrained on new labels and data. A fresh blind sample must be drawn before the gate 3 pull eats the remaining unseen stars. Its pass also rests on a post-hoc archive correction (0.944 to 0.958), and its CI (0.921 to 0.986) still reaches below 0.95.

### Gate 5

- **Resolved: the 154 EPW test hosts are held out on Shaula main** since PR 47 merged on 2026-12-18. Shaula PR 52 (2026-12-23) found two of them are Kepler training stars under KIC IDs (TIC158324245 = KIC9941662, TIC271354351 = KIC9595827); Henrique chose to keep them in training and exclude them from grading.
- **There are no impostors to test precision on.** Every EPW target is a planet, so gate 5 measures recovery only. The noise-night check is a weak proxy: those nights still hold the planet’s faint dip, and 4% reach MES 7.1, so a flag there is not clearly false.
- **The test mostly measures Shaula.** Nights are picked to be detectable, and Shaula already reaches MES 7.1 on 87 to 93% of targets. A model that flags anything with a clear dip would pass, so gate 5 says little about Fang’s judgement.
- **Ground-like training rows are simulated.** Cutting TESS curves to 4 hours and adding sampled noise misses real ground effects: airmass trends, meridian flips, clouds, filter changes and per-night zero points. The go/no-go evaluation runs on the simulation, so a pass there may not carry over to real nights.
- **The threshold comes from TESS rows.** Ground scores may sit on a different scale, and with no ground negatives there is no clean way to set a ground threshold.
- **Known-ephemeris recovery is not discovery.** Even a pass would not show Fang can find new planets in ground data; EPW only ever observes known planets.

### Process

- **Resolved: one Shaula branch carries gate 5 code.** PR 47 merged `claude/project-thread-itb331`, with the depth fix, into main.
- **Several results live only in project files or unpushed branches.** Seed bagging is on an unpushed Fang branch with a patch in `fang-patches/seed-bagging/`. Reports live in `/mnt/project-files/`, not in either repository.

## Working rules

These are Henrique’s standing rules for anyone working on the gates.

- **Fang sessions do not change Shaula code.** Write a markdown brief in `/mnt/project-files/shaula-prompts/` and let Shaula’s own agent do or review the work.
- **Describe star profiles, never star lists,** when asking Shaula for data; Shaula picks with its `star-finder` skill.
- **Never train on the sealed gate 4 blind stars** or the gate 5 test hosts. Each test set is scored once.
- **Exoplanet Watch work stays on separate branches** in both repositories, never main.
- **Push, open PRs and run training only with Henrique’s OK.** Nested evaluations are allowed in the cloud environment.
- **Precision is the hard constraint.** False positives are the costly error; recall is what we grow. Model selection uses average precision.
- **Derived features are Shaula’s job,** not Fang’s.

## Sources

- [NASA Exoplanet Archive TOI table](https://exoplanetarchive.ipac.caltech.edu/) (TAP query of `toi`, fetched 2026-12-15; `pscomppars` and `keplernames` queried 2026-12-18)
- [Exoplanet Watch](https://epw.ipac.caltech.edu/) and its [catalogue JSON](https://epw.ipac.caltech.edu/results/datasets/exoplanet_watch_results.json), fetched 2026-12-18
- [Gate 5 groundwork: Exoplanet Watch](https://claude.ai/artifact/9c9aAA2KShgF56RK4eNwMN)
- [Fang PR 10](https://github.com/rachzy/fang/pull/10) (schema v7), [Shaula PR 45](https://github.com/rachzy/shaula/pull/45) (held-out guard), [Shaula PR 46](https://github.com/rachzy/shaula/pull/46) (epoch check), [Shaula PR 47](https://github.com/rachzy/shaula/pull/47) (ground mode review, merged 2026-12-18), [Shaula PR 49](https://github.com/rachzy/shaula/pull/49) (tess-diverse600), [Shaula PR 50](https://github.com/rachzy/shaula/pull/50) and [PR 51](https://github.com/rachzy/shaula/pull/51) (blind tranche 2026-12-22), [Shaula PR 52](https://github.com/rachzy/shaula/pull/52) (physical-star guard)
- Project files: `fang-reports/` (gate results), `blind-test/tess-blind-20261215/` (gate 4 set), `epw-gate5/` (gate 5 set, scripts, patches), `shaula-prompts/` (briefs)

## Update 2026-12-22: Shaula PR 49 and release candidate

**Four-seed evaluation.** Fang `039ceb3` (code identical to the Gate 3 run), recipe-v6, seeds 42, 1, 2 and 3, on the Gate 3 inputs plus Shaula PR 49 (600 new TESS stars, +282 planet rows, +213 FP TOIs). TESS precision 0.9545, 0.9559, 0.9550, 0.9517 (Gate 1 passes; it failed at 0.9477 on the Gate 3 data alone), mean R@P 0.95 0.715, AP 0.926, recall at threshold 0.658. The extra false-positive TOIs raised and steadied the TESS thresholds (0.875 to 0.893 per seed against 0.817 to 0.851), which bought precision with about 3 points of recall. Kepler's worst seed is 0.9536.

**Release candidate.** Run `20261223T012708Z-a4e58491`: recipe-v6, seed 42, schema v8, Shaula main `d40992e2`; ships the stack with TESS threshold 0.903 and Kepler 0.468.

**Gate 4, fresh tranche 1.** 50 stars (22 hosts, 28 FP/FA-only) drawn with seed 20261222 from a saved ranked pool (Shaula PRs 50, 51), sealed before the model existed and scored once:

| Stars | Planets | Flagged | False flags | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| All 50, as graded | 20 | 16 | 0 | 1.000 | 0.800 |
| 47 never seen (see below) | 17 | 14 | 0 | 1.000 | 0.824 |

14 flags are short of the gate's 50, so precision is only bounded below at about 0.81 (one-sided 95%). Henrique accepted the candidate on this tranche (2026-12-22); more tranches can continue the ranked pool at host rank 23 and FP rank 29.

**Gate 4, tranche 2: rules (fixed 2026-12-24, before extraction; Henrique).** 150 more stars from the same ranked pool: every
remaining confirmed host that is not in training under any ID (about 64, from rank 23) and the next FP/FA-only stars from rank
29. Fang's own check found 13 of the 77 remaining hosts in training under a Kepler ID; they are skipped before extraction.

- **Model:** release candidate `20261223T012708Z-a4e58491`, frozen, at its TESS threshold 0.902840, with schema v8.
- **Scored once,** with tranche 1's `grade_blind.py` and archive check.
- **Pass:** precision of at least 0.95 on at least 50 flags, pooling the 14 valid flags of tranche 1. Tranche 2 is also
  reported alone, with recall and star-bootstrap intervals. Fewer than 50 flags is no verdict.
- This uses up the pool's confirmed hosts: a later model needs a new pool.

**Tranche 2, rules changed on 2026-12-25 (Henrique), before any star was picked or extracted.** Fang was retrained after
Shaula corrected TESS periods below 0.5 d (PR 54), so the test now judges that model. Where they differ, these replace the
rules above; everything else stands.

- **Model:** `20261225T091323Z-fb39d784`, frozen, at its TESS threshold 0.909497, schema v8. `model.joblib` sha256 starts
  `b8de5603344b3651`.
- **Extraction:** Shaula commit `bd91340a`, which has the corrected search, so the stars are measured as the training data
  was. All other settings are tranche 1's.
- **Pass:** precision of at least 0.95 on at least 50 flags from tranche 2 **alone**. Tranche 1's 14 flags came from the
  older model and no longer count. Fewer than 50 flags is no verdict. About 50 are expected, so that can happen.
- **Unseen** is checked against the training stars of this exact model, under every known ID, before scoring. Any pool star
  used to develop or check the period fix is skipped too.
- **Blended neighbours** (added 2026-12-25 with Henrique, after the star list was fixed and before any result was seen): a
  tranche star within 21 arcsec, one TESS pixel, of a training star is not graded, since the two light curves mix. This
  leaves out one star, TIC31858844, 5.3 arcsec from the training star TIC31858843 (TOI-1069.01). It stays in the sealed
  set and is reported separately. The test grades 149 stars.

**Gate 4, tranche 2: result (2026-12-25): no verdict, one flag short.** Seal `a5bab942` (Shaula, local), 165 hashes
verified, no star in this model's training under any known ID, scored once. Outputs in `reports/rc-20261225/blind`
(git-ignored).

| | Rows | Planets | Flagged | TP | FP | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 149 graded stars | 361 | 59 | 49 | 47 | 2 | 0.959 | 0.797 |

- **The 50-flag minimum was missed by one,** so this is neither a pass nor a fail. The rule is not changed after the
  result, and tranche 1's 14 flags are not added back.
- **What it shows:** measured precision is above 0.95; the one-sided 95% lower limit is 0.877. Star-bootstrap 95%
  intervals: precision 0.89 to 1.00, recall 0.69 to 0.90. Nested evaluation gave 0.958 and 0.681 on TESS.
- **False flags:** TOI-3524.01 (0.967) and TOI-3146.01 (0.965), both hot-Jupiter-like (3.3 and 3.6 d, 13.6 and 16.0
  Earth radii). Of 71 catalogued false positives, 69 were rejected.
- **Not counted:** one flagged row has no accepted label (TOI-1921.01, 0.974). TIC31858844, left out beforehand, was not
  flagged, so leaving it out did not decide the outcome. Its main signal has the neighbour's 2.978 d period, so the
  light curves do mix.
- **The pool has no confirmed hosts left.** Another blind test needs a new pool.

**Tranche 2, one more run as a regression check: rules (fixed 2026-12-25, before the run; Henrique).** Both false flags are
listed as a TOI on a second star less than 4 arcsec away. Fang now marks such flags `WHICH_STAR` in `host_check` (schema
v10). The idea came from these two stars, so this run only checks that nothing else changed. It does not count for this gate,
and the result above stands.

- **Same frozen model and cutoff,** and copies of the same 150 files with Shaula's twin columns added (PR 57, TOI table of
  2026-12-22). The code is committed before the run.
- **Pass, all of:** the model file is unchanged; all 373 rows have exactly the saved scores and predictions; of the 49
  graded flags, the 47 planets are `CLEAR` and only TOI-3146.01 and TOI-3524.01 are `WHICH_STAR`; TOI-1921.01, flagged
  without an accepted label, is `CLEAR`.
- **If anything differs,** the run fails and is reported. The marking rule is not adjusted on these stars.

**Regression run: result (2026-12-25): passed, run once.** Fang `47ba1cb`, Shaula `d6f5ce04`. All 373 scores and predictions
are identical to the saved ones. The 47 planets and TOI-1921.01 are `CLEAR`; only TOI-3146.01 and TOI-3524.01 are
`WHICH_STAR`. Outputs in `reports/twin-check/rerun` (git-ignored). The official result stays 47 right and 2 wrong.

**Cross-ID overlaps (Shaula PR 52, 2026-12-23).** The holdout guard matched IDs, not stars. 15 holdout stars are Kepler training stars under KIC IDs: 10 in tess-blind-20261215, 3 in this tranche, 2 in the gate 5 set. Henrique kept them in training and excluded them from grading. 22 training stars have rows under both a KIC and a TIC ID; in the four-seed evaluation 16 to 21 of them were split across folds, but dropping them moves TESS precision by about +0.001 and R@P 0.95 by +0.01 to +0.016, so the metrics were not inflated.

**Gate 5 smoke test (2026-12-23).** Not the gate: the release candidate on the 35 Exoplanet Watch planets whose hosts are training stars (148 qualifying nights) and 113 noise nights, through Shaula's ground mode. It recovers 0 of 35; every score is 0.015 to 0.023. On the same planets' own training rows it scores 0.98, falling to 0.03 when the columns empty on ground rows (14 of 42 features always) are blanked. A ground model needs training rows with that pattern.
