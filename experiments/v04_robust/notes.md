# v04_robust

v03 plus robust price-history features

Date: 2026-12-21 | code: 45afcbf

## What changed compared with the previous version

(fill in)

## Hypothesis

(fill in: what should improve and why)

## Results

Validation year 2024 (8,780 hours), same hours for all models.

| Model | MAE | RMSE | pinball | cover50 | cover90 | width90 | MAE_top5 | MAE_post_spike |
|---|---|---|---|---|---|---|---|---|
| v03 `lightgbm_q_cal` | 13.664 | 26.874 | 4.206 | 0.484 | 0.880 | 51.18 | 56.28 | 50.00 |
| v04 `lightgbm_q` (not calibrated) | 13.51 | 26.40 | 4.27 | 0.39 | 0.77 | 38.79 | 55.34 | 48.16 |
| v04 `lightgbm_q_cal` | 13.45 | 26.40 | 4.15 | 0.48 | 0.87 | 49.96 | 56.94 | 46.46 |

Criteria: MAE_post_spike -7.1% (needed -5%): met; pinball 4.15 < 4.21: met; MAE 13.45 <= 13.66:
met; cover50 0.48: met; cover90 0.87 (needed 0.87-0.93): <fill in from score.csv>.

## Conclusions

- Accepted by the rules: pinball 4.154 vs 4.206, MAE 13.45 vs 13.66, cover50 0.477, cover90 0.873.
- The goal of the version is met: MAE on post-spike days fell from 50.00 to 46.46 (-7%).
- Worse: MAE on the top 5% hours (56.94 vs 56.28) and bias (ME -1.78 vs -1.38).
- The overall gain is not statistically significant (Diebold-Mariano p = 0.152).
- The uncalibrated model covers only 0.768 of the 90% interval, so calibration is required.
- Decision: keep as champion.