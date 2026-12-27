# DE Day-Ahead Price Forecast

Probabilistic day-ahead electricity price forecasting for Germany (DE-LU), hourly, with quantiles.

**Status: data collection phase.** All candidate models run daily and are recorded. No production model has been chosen yet.

**Monitoring dashboard:** https://ekakatya.github.io/dayahead-de-price-forecast/

## Models under evaluation

| Model | What it is | Needs wind and solar |
|---|---|---|
| `naive_q` | yesterday’s price with error quantiles | no |
| `lear_nw` | LEAR (LASSO per hour) | no |
| `lear` | LEAR | yes |
| `lgbm_nw` | LightGBM with gas and CO2 | no |
| `lgbm_v04` | LightGBM with robust price history | yes |
| `lgbm_v05` | v04 plus gas and CO2 | yes |

LightGBM is retrained weekly, LEAR daily.

## What the dashboard shows

Three lines: **naive**, **LEAR** and **LightGBM**. For LEAR and LightGBM the variant depends on the data available when the forecast is made. It also shows errors and data quality.

*Before the auction* shows only forecasts made before 12:00 German time. *With wind and solar* is for research: wind and solar forecasts are often published too late to be used.

## Schedule

The `daily forecast` workflow is triggered by cron-job.org at 10:15, 11:15 and 20:00 German time.

## Where the data is stored

| Path in `live/` | Content |
|---|---|
| `journal/` | hourly forecasts of all models (`kind = live`; `backfill` rows are only for calibration) |
| `final.csv` | the issued forecast of each dashboard line and the variant used |
| `inputs/` | load, wind and solar forecasts and prices as known at each run |
| `versions.csv` | code commit, training date and fuel price dates behind each forecast |
| `quality.csv` | availability and gaps of every data source at each run |
| `runs.csv` | which models ran or were skipped, and why |
| `scores.csv` | daily MAE, pinball loss and 90% coverage per model |

Gas (Yahoo Finance) and CO2 (EEX) prices are not stored in the repository. Electricity data comes from the ENTSO-E Transparency Platform.

## Run locally

```bash
pip install -e ".[dev]"              # ENTSOE_TOKEN goes into .env
python scripts/update_data.py        # download data
python scripts/build_dashboard.py    # build site/index.html from live/
pytest -q
```

The live journal is written by GitHub Actions only: do not run `run_live.py` locally.

More detail: [model documentation](Model%20documentation%20day-ahead%20price%20forecast,%20DE-LU.md), [experiments](experiments/), [tests](TESTING.md).
