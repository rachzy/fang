# The two false positives of the second blind TESS test

On 2026-12-25 Fang's release candidate (`20261225T091323Z-fb39d784`) scored 149 TESS stars it had never seen. It called 49
signals planets: 47 are confirmed planets and 2 are listed as false positives, TOI-3146.01 and TOI-3524.01. This note
explains those two.

**In short:** both dips look like a hot Jupiter's in almost everything Fang measures. Each is also listed as a second TOI on
a star less than 4 arcsec away, which TESS cannot separate. ExoFOP gives that as the reason for rejecting TOI-3146.01. For
TOI-3524.01 it gives no reason, but the signal is the same as TOI-3522.01's (found after this note was first written).

These are blind-test stars. Nothing here may be used to tune Fang or choose a model.

## The two candidates

| | TOI-3146.01 | TOI-3524.01 |
| --- | --- | --- |
| Star | TIC 360816293 | TIC 106224626 |
| Fang's score (TESS cutoff 0.909) | 0.965 | 0.967 |
| LightGBM / SVM / ExtraTrees | 0.981 / 0.980 / 0.746 | 0.993 / 0.941 / 0.792 |
| Period | 3.55 days | 3.34 days |
| Transit length | 2.8 hours | 2.3 hours |
| Depth | 1.7% | 2.4% |
| Apparent radius, if a planet of this star | 16.0 Earths | 13.6 Earths |
| Share of the measured light that is the target's (`crowdsap`) | 46% | 17% |
| Neighbour that could most easily cause the dip | 3.5 arcsec away | 3.8 arcsec away |
| Status on ExoFOP (read 2026-12-25) | False positive | False positive |

All three base models agreed on both, so neither error comes from one model or from a borderline score.

## Why astronomers rejected them

**TOI-3146.01: right signal, wrong star.** ExoFOP says it was "retired as TFOP NPC due to match to same signal as
TOI 3145.01 (TIC 360816296)"; NPC means nearby planet candidate. That star is 3.5 arcsec away and almost equally bright (TESS magnitude 12.13 against 12.21).
One TESS pixel covers about 21 arcsec, so both stars fall in the same pixel. TOI-3145.01 is still an open planet candidate:
the dip may yet prove to be a planet, but not one of the star Fang was asked about.

**TOI-3524.01: also a twin, but no stated reason.** ExoFOP lists it as a false positive with no explanation and no follow-up
files. The same signal is listed as TOI-3522.01 on TIC 106224627, 3.7 arcsec away and brighter (TESS magnitude 12.91
against 13.50). With that entry's more precise period, 3.3412415 days, the two published transit times line up within a
minute after 326 orbits. So it is one signal listed on two stars. Which star dims is not settled: TOI-3522.01 is still an
open planet candidate. That this is why TOI-3524.01 was rejected is our inference. The field is crowded: the star lies 1.6
degrees from the plane of the Milky Way, Shaula counts 86 catalogued neighbours, and only 17% of the measured light is its
own.

## Why Fang was fooled

**1. The usual warning signs of a double star are absent.** The table compares them with the 177 planets and 58 catalogued
false positives in training that also look like hot Jupiters (2 to 6 days, 10 to 20 Earth radii).

| Clue | TOI-3146.01 | TOI-3524.01 | Typical planet | Typical false positive |
| --- | --- | --- | --- | --- |
| Secondary eclipse, signal to noise | -1.0 | -0.9 | 0.4 | 1.9 |
| V-shape of the dip (higher is more pointed) | 0.35 | 0.23 | 0.33 | 0.60 |
| Odd against even dips, sigma | 1.5 | 0.6 | 0.9 | 1.2 |
| Shift of the light's centre, sigma | 4.2 | 2.7 | 3.9 | 4.3 |

In LightGBM, the strongest pushes towards "planet" were the small secondary eclipse, the strong signal, and a transit length
that fits the star.

**2. The shift of the light's centre could not help.** It is meant to reveal a dip from another star. Here the neighbours sit
within a fifth of a pixel, so the shift is tiny, and planets and false positives have similar values anyway.

**3. Fang barely uses the crowding.** Both stars share their light heavily: no hot-Jupiter-like training planet has a lower
`crowdsap` than TOI-3524.01. LightGBM did count this against them, but far too little. Replacing the crowding with a clean
0.95 moves the final scores by less than 0.01. Real planets are also found around crowded stars (14 against 8 false
positives below 0.5 in the same group), so crowding alone cannot settle it.

**4. Fang never sees the close neighbour.** Shaula records the neighbour that could most easily cause the dip, but Fang
withholds those columns. They did not improve TESS results when tested on 2026-12-15, because most planets also have some star nearby that
could, in principle, cause the dip.

## Is this a wider problem?

- In this blind test, Fang rejected 9 of the 11 catalogued false positives that look like hot Jupiters, and 69 of all 71.
- In nested evaluation on the training data, it rejected 55 of 58 such false positives. Three others were flagged.
- It found 42 of the 50 hot-Jupiter-like planets in the blind test. A stricter cutoff would lose some of those: both false
  positives score above 0.96.

So this is a known hard group, not a new failure. Two cases are too few to estimate how often it happens.

## What could help

1. **Check each flag for a twin.** Look for another TOI on a different star within one TESS pixel (21 arcsec) whose period is
   the same, half or double (within 0.2%). Mark such a flag "which star?" rather than reject it: some are real planets. The
   model does not change. The numbers are in the next section.
2. **Fill in the missing neighbour data, then test neighbour clues again, on training data only.** The whole
   `tess-diverse600` batch (37% of the TESS training rows) has none. A star within 5 arcsec that needs an eclipse shallower
   than 5% appears for 27 of 340 catalogued false positives and 8 of 571 confirmed planets, but Fang already rejects all 27.
   Among its held-out flags with neighbour data, this rule removes 3 planets and no false flags.
3. **Use sharper images.** A telescope that separates the two stars shows directly which one dims.

## A stricter cutoff or a twin check?

Replayed on saved scores on 2026-12-25; nothing was trained. The training columns are TESS signals scored by models that had
not seen their stars.

| | Training: planets / false flags | Precision | Recall | Blind test: planets / false flags |
| --- | --- | --- | --- | --- |
| Today (`min_precision` 0.96, cutoff 0.909) | 571 / 21 | 0.964 | 0.631 | 47 / 2 |
| `min_precision` 0.97 (cutoff 0.929) | 515 / 18 | 0.966 | 0.569 | 47 / 2 |
| Today, flags with a twin held back | 567 / 18 | 0.969 | 0.627 | 47 / 0 |

- **A stricter cutoff does not reach these two.** Only a cutoff above 0.9665 drops both, and it drops 9 of the 47 planets
  too. `min_precision` stays at 0.96.
- **The blind column is not evidence for the twin check,** because the idea came from these two cases. On the training
  stars the precision gain is small and uncertain (+0.005, 95% interval -0.000 to +0.011).
- **One of the 21 false flags is a real planet.** TOI-4528.01 is a second catalogue entry for the star of TOI-4545.01, the
  known planet K2-295 b, and Shaula labels it a false positive. Counted correctly, and marking only twins on a different
  star, the check goes from 572 / 20 to 568 / 18 (precision 0.966 to 0.969): 4 planets marked for 2 false flags. Two TIC
  IDs for one star should not get the "which star?" mark.
- **Do not use the twin's own status** (candidate, planet or false positive). It would give away the answer.
- **It finds only twins that already have a TOI.** For a new star with none, Shaula would have to search the neighbour's
  light curve. Some TOI entries were also added later, so the gain must be replayed with the catalogue as it stood then.

## Running this blind set again

Henrique approved one more use of this set on 2026-12-25: a regression check of the twin check.

- **Same frozen model and cutoff.** Every score must be identical to the saved ones. Of the 49 flags, the 47 planets must
  stay unmarked and only TOI-3146.01 and TOI-3524.01 may be marked "which star?". Only flags get the mark: five false
  positives that Fang already rejects also have a twin, and stay rejected.
- **It shows that nothing else broke,** not that precision improved. It does not count for Gate 4 and must not be used to
  adjust the rule.
- **After a retrain, scores will move,** so "only two rows change" no longer applies. A retrained model is judged on
  training data and then on a new blind set.

## How this was checked

- Scores and inputs: the saved blind-test predictions and the frozen model.
- Comparisons: held-out scores from the model's own nested evaluation, never scores on rows it was trained on.
- Contributions: LightGBM's per-prediction contributions, plus changing one input at a time. They describe the model, not
  the physical cause.
- Twins: the TOI table saved on 2026-12-22, applied to all 592 held-out TESS flags whatever their label.
- Public record: ExoFOP pages of [TIC 360816293](https://exofop.ipac.caltech.edu/tess/target.php?id=360816293),
  [TIC 360816296](https://exofop.ipac.caltech.edu/tess/target.php?id=360816296),
  [TIC 106224626](https://exofop.ipac.caltech.edu/tess/target.php?id=106224626) and
  [TIC 106224627](https://exofop.ipac.caltech.edu/tess/target.php?id=106224627). Statuses can change.
