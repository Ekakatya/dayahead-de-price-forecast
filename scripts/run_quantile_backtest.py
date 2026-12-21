"""Train a quantile model, backtest it on the validation year (2024) and save it as a version.

Usage:
    python scripts/run_quantile_backtest.py v01_baseline "first quantile LightGBM"
    python scripts/run_quantile_backtest.py v03_asinh "asinh target" \
        --target-transform asinh --calibrate
    python scripts/run_quantile_backtest.py v04_robust "robust history" \\
        --target-transform asinh --feature-set robust --calibrate

The model is trained once on 2019-2023 and then forecasts every day of 2024 (no retraining in
between). 2025 stays untouched as the final test. With --calibrate the trained model is also
wrapped in the rolling calibration, and the saved version is the calibrated model; the
uncalibrated one stays in the same run for comparison. Every run is saved as a separate, never
overwritten version (see src/dayahead/experiments.py).
"""

import argparse
import sys

import pandas as pd

from dayahead.config import (
    CALIBRATION_MIN_DAYS,
    CALIBRATION_WINDOW_DAYS,
    EXPERIMENTS_DIR,
    FUNDAMENTALS_PATH,
    PRICES_PATH,
)
from dayahead.experiments import save_experiment
from dayahead.features import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
    seasonal_naive,
)
from dayahead.validation import run_quantile_backtest, score_quantiles

TRAIN = ("2019-01-08", "2023-12-31")
VALIDATION = ("2024-01-01", "2024-12-31")

parser = argparse.ArgumentParser(description="Backtest a model version and save it.")
parser.add_argument("version", help="name of the version, e.g. v01_baseline (a name is used once)")
parser.add_argument("description", help="one line: what this version is")
parser.add_argument("--target-transform", choices=["asinh"], help="train on transformed prices")
parser.add_argument(
    "--feature-set",
    choices=["base", "robust"],
    default="base",
    help="base = the 22 features of v01-v03; robust = plus 4 robust price-history features",
)
parser.add_argument("--calibrate", action="store_true", help="add the rolling calibration")
args = parser.parse_args()

if (EXPERIMENTS_DIR / args.version).exists():
    sys.exit(f"{args.version} already exists; saved versions are never overwritten.")

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)

print(f"Training the quantile LightGBM on {TRAIN[0]} -> {TRAIN[1]} ...")
feature_columns = ALL_FEATURE_COLUMNS if args.feature_set == "robust" else FEATURE_COLUMNS
lightgbm = QuantileLightGBM(
    fundamentals, target_transform=args.target_transform, feature_columns=feature_columns
)
lightgbm.fit(prices, *TRAIN)

models = [
    naive(),
    seasonal_naive(),
    HistoricalErrorQuantiles(naive()),
    HistoricalErrorQuantiles(seasonal_naive()),
    lightgbm,
]
main_model = lightgbm
if args.calibrate:
    main_model = RollingCalibration(
        lightgbm,
        out_of_sample_from=VALIDATION[0],
        window_days=CALIBRATION_WINDOW_DAYS,
        min_days=CALIBRATION_MIN_DAYS,
    )
    models.append(main_model)

print(f"Forecasting every day from {VALIDATION[0]} to {VALIDATION[1]} ...")
actual, forecasts = run_quantile_backtest(prices, models, *VALIDATION)

config = {"train": TRAIN, "validation": VALIDATION, **main_model.describe()}
folder = save_experiment(
    args.version, args.description, config, actual, forecasts, main_model.name, model=main_model
)

print(f"\n{len(actual)} hours scored")
print(score_quantiles(actual, forecasts).round(2).to_string())
print("\ncover50 / cover90 should be close to 0.50 / 0.90;")
print("at the same coverage a narrower width is better.")
if args.calibrate:
    print("\nlightgbm_q = the model of this version without calibration;")
    print("lightgbm_q_cal = the same model with the rolling calibration (the saved model).")
print(f"\nVersion saved to {folder}")
print("Earlier versions side by side: python scripts/compare_versions.py")


print(f"\n{len(actual)} hours scored")
print(score_quantiles(actual, forecasts).round(2).to_string())
print("\ncover50 / cover90 should be close to 0.50 / 0.90;")
print("at the same coverage a narrower width is better.")
print(f"\nVersion saved to {folder}")