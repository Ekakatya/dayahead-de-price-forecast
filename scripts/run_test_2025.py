"""The final out-of-sample test on 2025, run once.

The saved v04 and v05 models are loaded as they are (trained on 2019-2023, no retraining), LEAR is
refitted day by day as it was on 2024. Nothing may be tuned on these results.

Usage: python scripts/run_test_2025.py
"""

import sys

import pandas as pd

from dayahead import storage
from dayahead.config import (
    EXPERIMENTS_DIR,
    FUNDAMENTALS_PATH,
    LOCAL_EXPERIMENTS_DIR,
    PRICES_PATH,
)
from dayahead.data import day_hours
from dayahead.evaluation import diebold_mariano, pinball_by_day
from dayahead.experiments import current_commit, forecasts_to_frame
from dayahead.lear import LEAR
from dayahead.models import HistoricalErrorQuantiles, RollingCalibration, naive
from dayahead.sources import FUELS_PATH, add_fuel_features
from dayahead.validation import run_quantile_backtest, score_quantiles

TEST = ("2025-01-01", "2025-12-31")
VERSIONS = ("v04_robust", "v05_fuel")
MIN_COVERAGE = 0.98

folder = EXPERIMENTS_DIR / "test_2025"
if (folder / "score.csv").exists():
    sys.exit(f"The 2025 test has already been run, see {folder}. It is used once.")

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
with_fuels = add_fuel_features(fundamentals, pd.read_parquet(FUELS_PATH))

# check everything before any result is seen, so that a data problem does not use up the test
hours = pd.date_range(day_hours(TEST[0])[0], day_hours(TEST[1])[-1], freq="h")
for name, frame in {"prices": prices.to_frame(), "fundamentals and fuels": with_fuels}.items():
    share = frame.reindex(hours).notna().all(axis=1).mean()
    if share < MIN_COVERAGE:
        sys.exit(f"{name}: only {share:.1%} of the hours of 2025 are complete. "
                 "Run: python scripts/update_data.py --full")

models = [naive(), HistoricalErrorQuantiles(naive()), LEAR(fundamentals)]
for version in VERSIONS:
    data_of_version = with_fuels if version == "v05_fuel" else fundamentals
    model = RollingCalibration.load(
        LOCAL_EXPERIMENTS_DIR / version / "models", data_of_version
    )
    model.name = version
    models.append(model)

print("Forecasting every day of 2025 (takes several minutes) ...", flush=True)
actual, forecasts = run_quantile_backtest(prices, models, *TEST)
score = score_quantiles(actual, forecasts)

month = actual.index.tz_convert("Europe/Berlin").month
monthly = pd.DataFrame(
    {name: (actual - frame[0.5]).abs().groupby(month).mean() for name, frame in forecasts.items()}
)
monthly.index.name = "month"

lear_loss = pinball_by_day(actual, forecasts["lear_q"])
p_values = {
    v: diebold_mariano(pinball_by_day(actual, forecasts[v]), lear_loss) for v in VERSIONS
}

folder.mkdir(parents=True, exist_ok=True)
score.to_csv(folder / "score.csv", index_label="model")
monthly.round(3).to_csv(folder / "mae_by_month.csv")
report = [
    "# Final test on 2025",
    "",
    f"Code: {current_commit()} | {len(actual)} hours of {len(hours)} scored",
    "",
    *[f"- {v} better than LEAR, Diebold-Mariano p = {p:.3f}" for v, p in p_values.items()],
]
(folder / "notes.md").write_text("\n".join(report) + "\n", encoding="utf-8")
storage.write(forecasts_to_frame(actual, forecasts),
              LOCAL_EXPERIMENTS_DIR / "test_2025" / "forecasts.parquet")

print(f"\n{len(actual)} hours\n{score.round(3).to_string()}")
print(f"\nMAE by month\n{monthly.round(2).to_string()}\n")
print("\n".join(report[4:]))
