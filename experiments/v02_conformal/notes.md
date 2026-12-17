# v02_conformal

The v01 model (not retrained) plus rolling recalibration of every quantile on its own recent
misses: an asymmetric variant of conformalized quantile regression (CQR).

## What changed compared with the previous version (v01_baseline)

**The model itself is the same.** The same trained LightGBM files (22 features, trained on
2019-2023) are loaded from v01. Nothing was retrained, so every difference in the results comes
from the calibration alone.

**New: a calibration layer** (`RollingCalibration` in `src/dayahead/models.py`) on top of the
quantile forecasts of v01. For every forecast day and every quantile level (5, 10, 25, 50, 75, 90,
95%):

1. Take the forecasts that the model made for the previous 90 days after the end of its training
   period (from 2024-01-01 on). Each of them was made with the information known before that day,
   so all of these days are out-of-sample for the model.
2. Compute the misses: actual price minus the forecast quantile, pooled over all hours of those days.
3. Shift the forecast quantile by the quantile of the misses at the same level, and sort the levels
   so that they never cross.

In words: if the 90% quantile was exceeded on 14% of the recent hours instead of 10%, it is moved up
until it would have been exceeded on 10%. If the median was above the real price too often, it is
moved down. The two sides of an interval are calibrated separately, because v01 missed on one side
more than on the other.

**Settings:** window 90 days, at least 30 out-of-sample days. During the warm-up (January 2024)
the v01 forecast is used unchanged.

**Unchanged:** features, training period, benchmarks, validation year 2024 and the scored hours.
The run contains the uncalibrated v01 model (`lightgbm_q`) next to the calibrated one
(`lightgbm_q_cal`), scored on exactly the same hours.

## Hypothesis

The quantiles of v01 are miscalibrated: cover50 0.405 and cover90 0.821; the lower and middle
quantiles are too high (57.6% of the prices below the median, 9.8% below q05) and the upper ones too
low (8.2% above q95). A shift learned from recent misses should bring the coverage close to the
promised 0.50 and 0.90, at the cost of wider intervals, and the pinball loss should stay equal or
improve. The accuracy of the median should hardly change. The calibration cannot help with rare
extreme events such as 12 December 2024: it moves each level by a constant and adds no information.

Success criteria, set before looking at the results:

- cover50 between 0.47 and 0.53, cover90 between 0.87 and 0.93;
- pinball loss not worse than v01 (4.412);
- rMAE not worse than v01 (0.508) by more than 0.02.

## Results

Validation year 2024 (8,780 hours), same hours for both models.

| Model | MAE | rMAE | pinball | cover50 | width50 | cover90 | width90 |
|---|---|---|---|---|---|---|---|
| v01 `lightgbm_q` | 14.15 | 0.508 | 4.412 | 0.405 | 16.69 | 0.821 | 45.72 |
| v02 `lightgbm_q_cal` | 13.81 | 0.50 | 4.28 | 0.48 | 19.41 | 0.88 | 52.76 |

Success criteria: all four met (cover50 0.48, cover90 0.88, pinball 4.28 < 4.412, rMAE improved).

## Conclusions

- The calibration works: coverage moved close to the promised values (cover50 0.40 -> 0.48,
  cover90 0.82 -> 0.88) at the cost of intervals about 15% wider. The pinball loss improved by 3%,
  so the trade is favourable.
- The median became slightly more accurate too (MAE 14.15 -> 13.81, -2.4%), because the level
  shift removed part of the upward bias of v01. ME changed from +1.84 to -1.19, which is normal for
  a median forecast of a right-skewed price.
- Compared with the benchmark intervals (`naive_q`): the same coverage (0.48 / 0.87) with intervals
  about 1.8x (50%) and 2.3x (90%) narrower, and less than half of the pinball loss (4.28 vs 9.04).
- Remaining gaps: coverage is still about 2 points below the promise (the first 30 days of January
  are not calibrated). RMSE hardly changed (26.47 -> 26.27): the extreme events of 12 Dec 2024 are
  still missed, as expected, because the calibration adds no information.
- Decision: keep. The calibrated model is the reference for the next versions, and the calibration
  layer will be applied on top of every new base model.