"""Add the rolling calibration to a saved model version and save the result as a new version.

Usage:
    python scripts/run_calibrated_backtest.py v02_conformal v01_baseline "v01 plus calibration"

No model is trained: the base model of the given version is loaded, so the only change between the
two versions is the calibration. The run also contains the uncalibrated base model, so the
before and after are scored on exactly the same hours.
"""

import argparse
import json
import sys

import pandas as pd

from dayahead.config import EXPERIMENTS_DIR, FUNDAMENTALS_PATH, LOCAL_EXPERIMENTS_DIR, PRICES_PATH
from dayahead.experiments import save_experiment
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
    seasonal_naive,
)
from dayahead.validation import run_quantile_backtest, score_quantiles

WINDOW_DAYS = 90      # recent days whose misses are used
MIN_DAYS = 30         # until this many out-of-sample days exist, the base forecast is used as it is

parser = argparse.ArgumentParser(description="Calibrate a saved model version and save the result.")
parser.add_argument("version", help="name of the new version, e.g. v02_conformal")
parser.add_argument("base_version", help="saved version to calibrate, e.g. v01_baseline")
parser.add_argument("description", help="one line: what this version is")
args = parser.parse_args()

if (EXPERIMENTS_DIR / args.version).exists():
    sys.exit(f"{args.version} already exists; saved versions are never overwritten.")
base_models = LOCAL_EXPERIMENTS_DIR / args.base_version / "models"
base_config_path = EXPERIMENTS_DIR / args.base_version / "config.json"
if not base_models.exists() or not base_config_path.exists():
    sys.exit(f"Base version {args.base_version} was not found (run it first).")

base_info = json.loads(base_config_path.read_text())
validation = tuple(base_info["config"]["validation"])

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)

base = QuantileLightGBM.load(base_models, fundamentals)
calibrated = RollingCalibration(
    base, out_of_sample_from=validation[0], window_days=WINDOW_DAYS, min_days=MIN_DAYS
)

models = [
    naive(),
    seasonal_naive(),
    HistoricalErrorQuantiles(naive()),
    HistoricalErrorQuantiles(seasonal_naive()),
    base,
    calibrated,
]
print(f"Forecasting every day from {validation[0]} to {validation[1]} ...")
actual, forecasts = run_quantile_backtest(prices, models, *validation)

config = {
    "base_version": args.base_version,
    "train": base_info["config"]["train"],
    "validation": validation,
    **calibrated.describe(),
}
folder = save_experiment(
    args.version, args.description, config, actual, forecasts, calibrated.name, model=calibrated
)

print(f"\n{len(actual)} hours scored")
print(score_quantiles(actual, forecasts).round(2).to_string())
print("\ncover50 / cover90 should be close to 0.50 / 0.90;")
print("at the same coverage a narrower width is better.")
print(f"\nVersion saved to {folder}")
