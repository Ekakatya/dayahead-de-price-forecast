"""Run all candidates on all folds, test the differences and apply the acceptance rule.

Usage:
    python scripts/run_folds.py stage1_v01_v04

The name of a run is used once. 2025 and later are never touched.
"""

import argparse
import sys
from dataclasses import asdict

import pandas as pd

from dayahead.config import EXPERIMENTS_DIR, FUNDAMENTALS_PATH, PRICES_PATH
from dayahead.folds import (
    FOLD_YEARS,
    STAGE1,
    TRAIN_START,
    AcceptanceRule,
    compare,
    fold_scores,
    run_fold,
    save_run,
    summarise,
    verdicts,
)

parser = argparse.ArgumentParser(description="Compare model candidates over several years.")
parser.add_argument("run", help="name of this run (used once)")
args = parser.parse_args()

if (EXPERIMENTS_DIR / "folds" / args.run).exists():
    sys.exit(f"run {args.run} already exists; saved runs are never overwritten.")

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
# nothing from the final test period may enter a development run
prices = prices[prices.index < pd.Timestamp("2025-01-01", tz="Europe/Berlin")]
fundamentals = fundamentals[fundamentals.index < pd.Timestamp("2025-01-01", tz="Europe/Berlin")]

rule = AcceptanceRule()
results = {}
for year in FOLD_YEARS:
    print(f"Fold {year}: training up to {year - 1}-12-31, forecasting {year} ...", flush=True)
    results[year] = run_fold(STAGE1, prices, fundamentals, year)
    days = results[year][0].index.tz_convert("Europe/Berlin").normalize().nunique()
    print(f"  {len(results[year][0])} hours on {days} days scored", flush=True)

scores = fold_scores(results)
tests = compare(results, STAGE1, rule)
decision = verdicts(scores, tests, rule)
config = {
    "train_start": TRAIN_START,
    "folds": FOLD_YEARS,
    "candidates": [asdict(c) for c in STAGE1],
    "rule": asdict(rule),
}
folder = save_run(args.run, config, results, scores, tests, decision)

columns = ["fold", "model", "hours", "MAE", "rMAE", "pinball", "cover50", "cover90"]
print("\n=== by fold ===")
print(scores[columns].round(3).to_string(index=False))
print("\n=== mean over folds (and std) ===")
print(summarise(scores).round(3).T.to_string())
print("\n=== pinball against the reference (negative = better) ===")
shown = tests[tests["loss"] == "pinball"].drop(columns="loss")
print(shown.round(4).to_string(index=False))
print(f"\n=== verdicts (decided on folds {rule.folds}) ===")
print(decision.round(4).to_string(index=False))
print(f"\nSaved to {folder}")
