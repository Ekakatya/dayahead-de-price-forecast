"""Quantile LightGBM against the benchmarks on the validation year (2024).

The model is trained once on 2019-2023 and then forecasts every day of 2024 (no retraining in
between). 2025 stays untouched as the final test.
"""

import pandas as pd

from dayahead.config import FUNDAMENTALS_PATH, PRICES_PATH
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    naive,
    seasonal_naive,
)
from dayahead.validation import run_quantile_backtest, score_quantiles

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)

print("Training the quantile LightGBM on 2019-01-08 -> 2023-12-31 ...")
lightgbm = QuantileLightGBM(fundamentals).fit(prices, "2019-01-08", "2023-12-31")

models = [
    naive(),
    seasonal_naive(),
    HistoricalErrorQuantiles(naive()),
    HistoricalErrorQuantiles(seasonal_naive()),
    lightgbm,
]
print("Forecasting every day of 2024 ...")
actual, forecasts = run_quantile_backtest(prices, models, "2024-01-01", "2024-12-31")

print(f"\n{len(actual)} hours scored")
print(score_quantiles(actual, forecasts).round(2).to_string())
print("\ncover50 / cover90 should be close to 0.50 / 0.90;")
print("at the same coverage a narrower width is better.")
