"""Update the data, forecast tomorrow with every model that can run now, score the past.

Usage: python scripts/run_live.py

Writes live/ (journal, scores.csv, README.md, last_day.png). The first run takes long: it trains
the weekly models and fills the last 90 days that the calibration needs.
"""

import sys

import numpy as np
import pandas as pd

from dayahead import pipeline, sources, storage
from dayahead.config import (
    FUNDAMENTALS_PATH,
    LOCAL_DATA_DIR,
    LOCAL_TZ,
    PRICES_PATH,
    ROOT,
)
from dayahead.data import day_hours
from dayahead.live import Live
from dayahead.report import write_report

now = pd.Timestamp.now(tz="UTC")
today = now.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
delivery = f"{today + pd.Timedelta(days=1):%Y-%m-%d}"

print("Updating data ...", flush=True)
for source in pipeline.default_sources():
    result = pipeline.update(source, LOCAL_DATA_DIR / "snapshots", False, now)
    print(f"  {source.name}: {result['status']} {result['message']}", flush=True)
pipeline.build_hourly()

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
if prices.reindex(day_hours(f"{today:%Y-%m-%d}")).isna().any():
    sys.exit("Today's prices are incomplete, no forecast is made.")
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
fuels = storage.read(sources.FUELS_PATH)
if fuels is None:
    fuels = pd.DataFrame({"ttf": np.nan, "co2": np.nan}, index=pd.DatetimeIndex([today]))
fundamentals = sources.add_fuel_features(fundamentals, fuels.reindex(columns=["ttf", "co2"]))

folder = ROOT / "live"
live = Live(prices, fundamentals, LOCAL_DATA_DIR / "live_models", folder / "journal")
print(f"Forecasting {delivery} ...", flush=True)
statuses = live.forecast(delivery, now, clock=lambda: pd.Timestamp.now(tz="UTC"))
for name, status in statuses.items():
    print(f"  {name}: {status}")
write_report(live.journal, prices, folder)
print(f"Report: {folder / 'README.md'}")
sys.exit(1 if any(s.startswith("failed") for s in statuses.values()) else 0)
