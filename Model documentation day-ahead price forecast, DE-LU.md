# Model documentation: day-ahead price forecast for Germany (DE-LU)

Ekaterina Babina · draft v0.1 · 11 December 2026

Status: draft. Items are marked implemented, planned or open. The document is updated together with the code.

## 1. Purpose and scope

The system publishes a probabilistic forecast of hourly day-ahead electricity prices for the German-Luxembourg bidding zone (DE-LU) every day before the auction closes. After the real prices are published it compares the forecast with benchmarks and monitors the quality of the model and of the data pipeline. This document describes the forecasting model: setup, data, features, training, validation and known limitations. The pipeline, monitoring and dashboard are described separately.

## 2. Forecast setup

| Item | Definition |
| --- | --- |
| Target | Day-ahead clearing price of DE-LU in EUR/MWh (SDAC prices, 'Sequence 1' on ENTSO-E) |
| Resolution | Hourly mean. The market moved to 15-minute intervals on 1 Oct 2025; the first version aggregates to hours and keeps the raw 15-minute data |
| Target day T | The delivery day being forecast (23, 24 or 25 local hours) |
| Issue day D | D = T - 1. The forecast is issued on D before the auction closes (about 12:00 CET); the daily job runs at about 08:00 UTC |
| Output | Median and quantiles 5, 10, 25, 50, 75, 90, 95% for every hour of T |
| Time convention | Data is stored in UTC; day boundaries and 'same hour' logic use local time (Europe/Berlin) |

## 3. Data

### 3.1 Sources

| Source | Content | Status |
| --- | --- | --- |
| ENTSO-E Transparency Platform (entsoe-py) | day-ahead prices (target and lags); day-ahead forecasts of load, solar, wind onshore and wind offshore | prices implemented; loaders for forecasts implemented, history download to be checked |
| TTF gas (yfinance or manual CSV) | gas price | planned; unofficial source |
| CO2 (EUA) | carbon price | open; no reliable free source |
| Open-Meteo | temperature, wind, radiation | optional |
| SMARD / Energy-Charts | actual generation and load | only for post-hoc error analysis, never as a feature |

### 3.2 What the data looks like (price history as of 7 Dec 2026)

- Coverage: 1 Jan 2019 onwards, a complete hourly grid of 69,552 hours.
- One day is missing at the source: 21 Nov 2026 (24 hours). The day is excluded from evaluation and not filled in.
- Mean price by year (EUR/MWh): 2019 37.7; 2020 30.5; 2021 96.8; 2022 235.4; 2023 95.2; 2024 78.5; 2025 89.3; 2026 129.3. Regime changes are large, which matters for training windows and for drift monitoring.
- Negative prices: 2,526 hours (3.6%), concentrated around midday; the lowest value is the price floor of -500 EUR/MWh. The highest hourly values reach about 937 EUR/MWh (3 Dec 2026). Neither negative prices nor spikes are clipped; quality on these regimes is reported separately.
- ENTSO-E forecasts of load, solar and wind arrive in 15-minute resolution with columns Forecasted Load, Solar, Wind Onshore and Wind Offshore. At 22:01 on 10 Dec the forecasts for 11 Dec were already published. Availability at the morning issue time and the historical coverage are still to be verified.

## 4. Information set and leakage rules

The model may only use what is known at issue time on day D.

1. Prices: all hours up to the end of day D, nothing from T.
2. Fundamentals for T: only day-ahead forecasts of load, solar and wind, never actual load or generation of T.
3. Fuel and carbon: the last value published before the issue time.
4. Calendar: known in advance.
5. One feature function is used in backtest and in live runs. It takes the data and the issue time, so the leakage rules are enforced in one place and covered by a test.
6. Data vintage: ENTSO-E serves the latest revision of the forecasts, not what was visible on the morning of D. Backtest results are therefore slightly optimistic. Live runs store a snapshot of the inputs at every run, so the live track record is free of this effect.
7. DST: 'same hour' always means local clock time; days with 23 and 25 hours are handled explicitly.

## 5. Feature catalogue

Notation: T is the target day, D = T - 1 the issue day, h an hour of T. Versions: v1 is the first model, v2 adds fuel data, v3 is a backlog of ideas.

### 5.1 Price history (v1)

Availability: everything up to day D is published before the issue time.

| Feature | Definition |
| --- | --- |
| price\_lag\_1d | price at hour h on day D |
| price\_lag\_2d | price at hour h on T - 2 |
| price\_lag\_7d | price at hour h on T - 7 (same weekday, last week) |
| price\_mean\_1d, price\_min\_1d, price\_max\_1d | mean, minimum and maximum over the hours of day D |
| price\_same\_hour\_mean\_7d | mean of hour h over T - 7 ... T - 1 |

### 5.2 Day-ahead fundamentals for T (v1)

Availability: day-ahead forecasts for T; publication time versus the morning issue time is to be verified.

| Feature | Definition |
| --- | --- |
| load\_forecast\_mw | day-ahead load forecast for hour h |
| solar\_mw | day-ahead solar forecast |
| wind\_onshore\_mw, wind\_offshore\_mw | day-ahead wind forecasts |
| wind\_total\_mw | onshore + offshore |
| residual\_load\_mw | load - solar - wind\_total; the main driver of the merit order |

### 5.3 Derived fundamentals (v1)

| Feature | Definition |
| --- | --- |
| residual\_load\_change\_1d | residual load at hour h on T minus residual load at hour h on D (forecast values for both days) |
| residual\_load\_ramp\_1h | residual load at hour h minus residual load at hour h - 1 (captures the evening ramp) |

### 5.4 Calendar (v1)

| Feature | Definition |
| --- | --- |
| hour | local hour of the day, 0..23 |
| day\_of\_week | 0..6 |
| month | 1..12 |
| is\_public\_holiday | Germany-wide public holidays; regional holidays are ignored |
| is\_dst\_day | the day has 23 or 25 hours |

The year is not used as a feature to avoid extrapolation.

### 5.5 Fuel and carbon (v2)

| Feature | Definition |
| --- | --- |
| ttf\_gas\_eur\_mwh | last TTF value known at issue time |
| ttf\_change\_5d | relative change over 5 trading days |
| co2\_eur\_t | EUA price; only if a reliable source is found, otherwise listed as a limitation |

Gas mostly explains the price level (the 2021-2022 crisis, the higher level in 2026), which price lags capture only with a delay.

### 5.6 Ideas backlog (v3)

- Temperature from Open-Meteo. Risk: actual weather is not a forecast, so it is only usable if archived forecasts are available.
- Scheduled cross-border exchanges (ENTSO-E).
- Planned unavailability of power plants (ENTSO-E).
- Recent price volatility and the share of negative hours.
- Neighbouring-country prices, lagged only.

### 5.7 Training table

One row is one (target day, hour) pair, about 8,700 rows per year. The label is the price of that hour; the features are built as of the issue time on the previous day.

## 6. Models

### 6.1 Benchmarks

- naive (implemented): price at the same local hour yesterday (T - 1).
- seasonal naive (implemented): price at the same local hour a week ago (T - 7).
- LEAR (planned): LASSO autoregression, the standard in the price forecasting literature, retrained daily on a rolling window.

### 6.2 Main model: LightGBM quantile regression (planned)

- One model per quantile (5, 10, 25, 50, 75, 90, 95%), with hour as a feature. Alternative: separate models per hour.
- Crossing quantiles are fixed by sorting.
- Hyperparameters are tuned offline with time-ordered cross-validation (Optuna), never inside the daily pipeline.
- Optional comparison: NHITS (neuralforecast).

### 6.3 Interval calibration

Conformalized quantile regression (CQR) on a calibration period right before the forecast date. Target: 50% and 90% intervals whose actual coverage is close to the nominal one.

### 6.4 Retraining

LightGBM: full retraining weekly; the daily run uses the stored model. LEAR: daily on a rolling window of 1-2 years.

## 7. Validation protocol

| Period | Role |
| --- | --- |
| 2019-2023 | development and tuning (time-ordered cross-validation) |
| 2024 | validation and model selection |
| 2025 | final out-of-sample test, used once |
| after launch | live period, the true out-of-sample track record |

- Rolling scheme, never a random split. Models are compared on exactly the same hours; days with missing inputs are dropped for all models.
- Point metrics (implemented): MAE, RMSE, bias (ME = forecast minus actual), rMAE relative to naive. MAPE is not used because of zero and negative prices.
- Probabilistic metrics (planned): pinball loss, CRPS from quantiles, coverage of the 50% and 90% intervals, interval width, PIT histogram, reliability diagram.
- Statistics (planned): Diebold-Mariano test with a multiple-comparison correction.
- Slices: hour, weekday, season, and regimes (peaks, negative prices, low wind).
- Drift stress test: train on 2019-2020 and run day by day through 2021-2022. Monitoring must raise an alarm, and retraining must partly fix the error.

## 8. Baseline results (validation year 2024, 8,784 hours)

| Model | MAE | RMSE | ME | rMAE |
| --- | --- | --- | --- | --- |
| naive | 27.83 | 44.31 | -0.14 | 1.00 |
| seasonal naive | 32.80 | 55.25 | -1.52 | 1.18 |

Any model must beat rMAE 1.00; the same threshold is the critical quality signal in monitoring. The year 2025 has not been used yet.

## 9. Links to monitoring

Drift (PSI and the KS test) is tracked for load\_forecast\_mw, residual\_load\_mw, ttf\_gas\_eur\_mwh and price\_lag\_1d. The thresholds from the project plan are starting values to be tuned on the backtest: PSI above 0.1 is a warning and above 0.2 is critical; a 30-day rMAE above 1 is critical; 90% coverage outside 85-95% is a warning and outside 75-98% is critical. When the input checks fail, the system publishes a fallback benchmark forecast and marks it fallback=true.

## 10. Known limitations

- ENTSO-E keeps only the latest revision of the forecasts, so the backtest uses revised inputs and is slightly optimistic compared with live results.
- There are no archived weather forecasts, so weather features are left for later.
- TTF comes from an unofficial source and a reliable free CO2 price is not available.
- Hourly aggregation hides the movement inside the hour that the market has traded since October 2025.
- Holidays are national only; regional differences are ignored.
- One day (21 Nov 2026) is missing at the source and excluded.
- Regime changes (2021-2022, higher level in 2026) limit how well old data represents the present.
- The live period is short at first, so live metrics are noisy for the first months.

## 11. Decisions and open questions

| # | Question | Options | Status |
| --- | --- | --- | --- |
| 1 | Feature set of the first model | v1 as listed in section 5 | proposed |
| 2 | Target transformation | raw price or asinh(price); monotone transformations preserve quantiles | to test on 2024 |
| 3 | Training window | expanding, rolling 2-3 years, or recency weights | to test on 2024 |
| 4 | TTF and CO2 source | yfinance, manual CSV, proxy | open |
| 5 | Fallback model | the plan says seasonal naive, but naive has the lower MAE in 2024 | decide from the backtest |
| 6 | Publication time of the ENTSO-E forecasts against the morning issue time | keep 08:00 UTC or move the job later | to verify |
| 7 | Resolution | hourly first, 15-minute later | decided: hourly |

## 12. Change log

- 0.1 (11 Dec 2026): first draft.
