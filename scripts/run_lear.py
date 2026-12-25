"""Backtest the LEAR benchmark on 2024 and compare it with saved model versions.

Usage: python scripts/run_lear.py              # compares with v04_robust and v05_fuel
"""

import argparse

import pandas as pd

from dayahead import storage
from dayahead.config import (
    EXPERIMENTS_DIR,
    FUNDAMENTALS_PATH,
    LOCAL_EXPERIMENTS_DIR,
    PRICES_PATH,
)
from dayahead.evaluation import diebold_mariano, pinball_by_day
from dayahead.experiments import forecasts_to_frame, load_forecasts
from dayahead.lear import LEAR
from dayahead.models import naive
from dayahead.validation import run_quantile_backtest, score_quantiles

VALIDATION = ("2024-01-01", "2024-12-31")

parser = argparse.ArgumentParser(description="Backtest LEAR.")
parser.add_argument("versions", nargs="*", default=["v04_robust", "v05_fuel"])
args = parser.parse_args()

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
print("Running LEAR day by day (refitted every day, takes several minutes) ...", flush=True)
actual, forecasts = run_quantile_backtest(
    prices, [naive(), LEAR(fundamentals)], *VALIDATION
)
storage.write(forecasts_to_frame(actual, forecasts),
              LOCAL_EXPERIMENTS_DIR / "lear" / "forecasts.parquet")

# compare on the hours that all have
hours = actual.index
loaded = {}
for version in args.versions:
    version_actual, version_forecasts = load_forecasts(version)
    hours = hours.intersection(version_actual.index)
    loaded[version] = version_forecasts["lightgbm_q_cal"]
table = {name: frame.loc[hours] for name, frame in forecasts.items()}
table |= {version: frame.loc[hours] for version, frame in loaded.items()}
score = score_quantiles(actual[hours], table)

folder = EXPERIMENTS_DIR / "benchmarks"
folder.mkdir(exist_ok=True)
score.to_csv(folder / "lear_score.csv", index_label="model")
print(f"\n{len(hours)} hours\n{score.round(3).to_string()}\n")

lear_loss = pinball_by_day(actual[hours], table["lear_q"])
for version in loaded:
    loss = pinball_by_day(actual[hours], table[version])
    print(f"{version} better than LEAR: Diebold-Mariano p = "
          f"{diebold_mariano(loss, lear_loss):.3f}")
