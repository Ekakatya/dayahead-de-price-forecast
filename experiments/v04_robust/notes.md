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

- The robust history features reduce the echo after spikes: MAE on the days after a spike day
  fell by 7.1% (50.0 -> 46.5), and the overall accuracy improved too (MAE -1.6%, RMSE -1.8%,
  pinball -1.3%).
- The spike days themselves are not helped: MAE on the 5% most expensive hours rose by 1.2%.
- Before calibration the model is clearly overconfident (cover90 0.77, 90% intervals 12% narrower
  than in v03); the calibration repairs most of it but the raw quantiles need regularisation.
- Over v01-v04 the ordinary hours improved (MAE -5%, pinball -6%, echo -19%) while the top 5%
  hours got slightly worse (+6.5%), because each step moves the median down. Rare scarcity events
  need new information, not a better treatment of the existing features.
- Decision: keep. The next candidates are recency weights (v05) and fuel prices (v06).
