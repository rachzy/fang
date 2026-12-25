# The two false positives of the second blind TESS test

On 2026-12-25 Fang's release candidate (`20261225T091323Z-fb39d784`) scored 149 TESS stars it had never seen. It called 49
signals planets: 47 are confirmed planets and 2 are listed as false positives, TOI-3146.01 and TOI-3524.01. This note
explains those two.

**In short:** both dips look like a hot Jupiter's in almost everything Fang measures. For TOI-3146.01 the dip is real but
belongs to the star next door, which TESS cannot separate. For TOI-3524.01 no reason has been published. A similar mix-up
is likely but not proven.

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

**TOI-3524.01: no public reason.** ExoFOP lists it as a false positive with no explanation and no follow-up files. The
setting suggests a blend. The star lies 1.6 degrees from the plane of the Milky Way, Shaula counts 86 catalogued
neighbours, and only 17% of the measured light is its own. This is an inference, not a finding.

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

1. **Check for close neighbours after Fang flags a signal.** For each flag, look for another star within one TESS pixel that
   could cause the dip, and for another TOI with the same period. That would have caught TOI-3146.01 without changing the
   model, and should mark such a flag "which star?" rather than reject it.
2. **Test a narrower neighbour clue, on training data only.** Among TESS training signals with neighbour data, a star within
   5 arcsec that needs an eclipse shallower than 5% appears for 27 of 340 catalogued false positives and 8 of 571
   confirmed planets. These limits were picked after seeing the two cases, so this is an idea to test, not evidence. Any gain
   needs a new blind set.
3. **Use sharper images.** A telescope that separates the two stars shows directly which one dims.

## How this was checked

- Scores and inputs: the saved blind-test predictions and the frozen model.
- Comparisons: held-out scores from the model's own nested evaluation, never scores on rows it was trained on.
- Contributions: LightGBM's per-prediction contributions, plus changing one input at a time. They describe the model, not
  the physical cause.
- Public record: ExoFOP pages of [TIC 360816293](https://exofop.ipac.caltech.edu/tess/target.php?id=360816293),
  [TIC 360816296](https://exofop.ipac.caltech.edu/tess/target.php?id=360816296) and
  [TIC 106224626](https://exofop.ipac.caltech.edu/tess/target.php?id=106224626). Statuses can change.
