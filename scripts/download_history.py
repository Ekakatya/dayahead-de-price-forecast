"""One-off: download day-ahead price history, keep the raw data and an hourly version."""

import pandas as pd

from dayahead.config import HISTORY_START, LOCAL_TZ, PRICES_PATH, RAW_PRICES_PATH
from dayahead.data import check_prices, fetch_day_ahead_prices, to_hourly

# end is exclusive: today + 2 days also covers tomorrow's prices if already published
end = (pd.Timestamp.now(tz=LOCAL_TZ).normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
print(f"Downloading {HISTORY_START} -> {end} ...")

raw = fetch_day_ahead_prices(HISTORY_START, end)
hourly = to_hourly(raw)

RAW_PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
raw.to_frame().to_parquet(RAW_PRICES_PATH)    # original resolution, nothing is lost
hourly.to_frame().to_parquet(PRICES_PATH)     # hourly version for the first model

print(f"raw rows: {len(raw)} -> {RAW_PRICES_PATH}")
print(f"hourly rows: {len(hourly)} -> {PRICES_PATH}")
for key, value in check_prices(hourly).items():
    print(f"{key}: {value}")
