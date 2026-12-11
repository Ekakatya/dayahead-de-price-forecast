"""One-off: download day-ahead load, wind and solar forecasts; keep raw data and an hourly file."""

import pandas as pd

from dayahead.config import (
    FUNDAMENTALS_PATH,
    HISTORY_START,
    LOCAL_TZ,
    RAW_LOAD_PATH,
    RAW_WIND_SOLAR_PATH,
)
from dayahead.data import (
    fetch_load_forecast,
    fetch_wind_solar_forecast,
    missing_hours_by_day,
    to_hourly,
)


def to_ranges(days):
    """Group sorted dates into (first, last) runs of consecutive days."""
    runs = []
    for day in days:
        if runs and (day - runs[-1][1]).days == 1:
            runs[-1][1] = day
        else:
            runs.append([day, day])
    return runs


# end is exclusive: today + 2 days also covers tomorrow's forecasts if already published
end = (pd.Timestamp.now(tz=LOCAL_TZ).normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
print(f"Downloading {HISTORY_START} -> {end} ...")

load_raw = fetch_load_forecast(HISTORY_START, end)
print(f"load forecast: {len(load_raw)} raw rows")
wind_solar_raw = fetch_wind_solar_forecast(HISTORY_START, end)
print(f"wind and solar forecast: {len(wind_solar_raw)} raw rows")

RAW_LOAD_PATH.parent.mkdir(parents=True, exist_ok=True)
load_raw.to_frame().to_parquet(RAW_LOAD_PATH)            # original resolution, nothing is lost
wind_solar_raw.to_parquet(RAW_WIND_SOLAR_PATH)
hourly = pd.concat([to_hourly(load_raw), to_hourly(wind_solar_raw)], axis=1)
hourly.to_parquet(FUNDAMENTALS_PATH)

print(f"\nhourly rows: {len(hourly)} -> {FUNDAMENTALS_PATH}")
print("\n--- coverage per column ---")
for column in hourly.columns:
    series = hourly[column]
    first = series.first_valid_index()
    last = series.last_valid_index()
    print(f"{column}: {first} -> {last} | missing share (whole span): {series.isna().mean():.4f}")

last_day = hourly.index.max().tz_convert(LOCAL_TZ).strftime("%Y-%m-%d")
for column in hourly.columns:
    gaps = missing_hours_by_day(hourly[column], HISTORY_START, last_day)
    runs = to_ranges(list(gaps.index))
    print(f"\n--- {column}: {len(gaps)} days with missing hours (total {int(gaps.sum())} h) ---")
    for first_day, last_in_run in runs[:10]:
        n_days = (last_in_run - first_day).days + 1
        print(f"{first_day} -> {last_in_run} ({n_days} days)")
    if len(runs) > 10:
        print(f"... and {len(runs) - 10} more ranges")
