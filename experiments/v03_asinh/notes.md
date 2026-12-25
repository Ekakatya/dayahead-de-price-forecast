# v03_asinh

A LightGBM trained on asinh-transformed prices, with the same rolling calibration as v02.

## What changed compared with the previous version (v02_conformal)

**New: the target of the model.** Instead of raw prices (EUR/MWh) the quantile models are trained
on `z = asinh((price - a) / b)`, where `a` is the median and `b` the median absolute deviation
of the training prices (2019-2023). The transformation is monotone, so a quantile of `z` maps back
to exactly the same quantile of the price; the forecasts are converted back with
`a + b * sinh(z)` and are in EUR/MWh as before. Large positive and negative prices are compressed,
so the few extreme hours weigh less in the training.

**Unchanged:** the 22 features (the lags are still raw prices), the training period 2019-2023,
the hyperparameters, the benchmarks, the validation year 2024 and the scored hours.

**Calibration:** from this version on every new model is evaluated together with the same rolling
calibration as v02 (window 90 days, at least 30 out-of-sample days). The saved model of the version
is the calibrated one, so `lightgbm_q_cal` of v03 is compared with `lightgbm_q_cal` of v02. The
uncalibrated asinh model (`lightgbm_q`) is in the same run and can be compared with `lightgbm_q`
of v01 to see the effect of the transformation alone.

## Hypothesis

In v01 the raw spikes dominate the squared-error-like part of the training signal and pull the
quantile models in ordinary hours towards the crisis levels of 2022 (the median was above the real
price in 57.6% of the hours). On the transformed scale the ordinary hours should be fitted more
accurately, so the accuracy of the median and the pinball loss should improve.

Risk: spikes weigh less, so the model may follow rare scarcity events (12 December 2024) even less
and the RMSE may get worse. The effect on the upper tail is therefore uncertain.

Success criteria, set before looking at the results (calibrated model against v02):

- pinball below v02 (4.28);
- MAE not above v02 (13.81);
- cover50 between 0.47 and 0.53 and cover90 between 0.87 and 0.93.

Also recorded, but not a criterion: the RMSE against v02 (26.27) and the width of the intervals.
If the pinball improves but the RMSE gets clearly worse (more than 3%), the version is kept with a
note about the trade-off.

## Results

Validation year 2024, same hours for all models. v03 values are from `score.csv`.

| Model | MAE | RMSE | rMAE | pinball | cover50 | width50 | cover90 | width90 |
|---|---|---|---|---|---|---|---|---|
| v01 `lightgbm_q` | 14.15 | 26.47 | 0.508 | 4.412 | 0.405 | 16.69 | 0.821 | 45.72 |
| v02 `lightgbm_q_cal` | 13.81 | 26.27 | 0.50 | 4.28 | 0.48 | 19.41 | 0.88 | 52.76 |
| v03 `lightgbm_q` (asinh, not calibrated) | 13.93 | 26.98 | 0.501 | 4.311 | 0.425 | 17.44 | 0.822 | 44.25 |
| v03 `lightgbm_q_cal` (asinh, calibrated) | 13.66 | 26.87 | 0.491 | 4.206 | 0.488 | 19.49 | 0.880 | 51.18 |

## Conclusions

- All three criteria are met: pinball 4.206 < 4.279, MAE 13.66 < 13.81, cover50 0.488, cover90 0.880.
- RMSE is 2.3% worse than v02 (26.87 vs 26.27), inside the 3% limit set before the run.
- The gain is small (pinball -1.7%) and its statistical significance has not been tested.
- Decision: keep. v03 is the reference for the next versions.
- Caveat: the run was made on uncommitted code (`c94d3c8+dirty`).
