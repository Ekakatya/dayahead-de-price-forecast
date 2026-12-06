"""Benchmark backtest on the validation year (2024). 2025 is kept as the untouched final test."""

import pandas as pd

from dayahead.config import PRICES_PATH
from dayahead.models import naive, seasonal_naive
from dayahead.validation import run_backtest, score

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]

results = run_backtest(prices, [naive(), seasonal_naive()], "2024-01-01", "2024-12-31")

print(f"{len(results)} hours scored ({results.index.min()} -> {results.index.max()})")
print(score(results).round(2))
