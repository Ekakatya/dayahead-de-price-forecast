"""Run a quantile model against the benchmarks on the validation year (2024) and save the version.

Usage:
    python scripts/run_quantile_backtest.py v01_baseline "first quantile LightGBM, default settings"

The model is trained once on 2019-2023 and then forecasts every day of 2024 (no retraining in
between). 2025 stays untouched as the final test. Every run is saved as a separate, never
overwritten version (see src/dayahead/experiments.py), so the evolution of the models stays visible.
"""

import argparse
import sys

import pandas as pd

from dayahead.config import EXPERIMENTS_DIR, FUNDAMENTALS_PATH, PRICES_PATH
from dayahead.experiments import save_experiment
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    naive,
    seasonal_naive,
)
from dayahead.validation import run_quantile_backtest, score_quantiles

TRAIN = ("2019-01-08", "2023-12-31")
VALIDATION = ("2024-01-01", "2024-12-31")

parser = argparse.ArgumentParser(description="Backtest a model version and save it.")
parser.add_argument("version", help="name of the version, e.g. v01_baseline (a name is used once)")
parser.add_argument("description", help="one line: what this version is")
args = parser.parse_args()

if (EXPERIMENTS_DIR / args.version).exists():
    sys.exit(f"{args.version} already exists; saved versions are never overwritten.")

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)

print(f"Training the quantile LightGBM on {TRAIN[0]} -> {TRAIN[1]} ...")
lightgbm = QuantileLightGBM(fundamentals).fit(prices, *TRAIN)

models = [
    naive(),
    seasonal_naive(),
    HistoricalErrorQuantiles(naive()),
    HistoricalErrorQuantiles(seasonal_naive()),
    lightgbm,
]
print(f"Forecasting every day from {VALIDATION[0]} to {VALIDATION[1]} ...")
actual, forecasts = run_quantile_backtest(prices, models, *VALIDATION)

config = {"train": TRAIN, "validation": VALIDATION, **lightgbm.describe()}
folder = save_experiment(
    args.version, args.description, config, actual, forecasts, "lightgbm_q", model=lightgbm
)

print(f"\n{len(actual)} hours scored")
print(score_quantiles(actual, forecasts).round(2).to_string())
print("\ncover50 / cover90 should be close to 0.50 / 0.90;")
print("at the same coverage a narrower width is better.")
print(f"\nVersion saved to {folder}")
print("Next: fill in notes.md there, commit, and tag the code: git tag model-" + args.version[:3])
