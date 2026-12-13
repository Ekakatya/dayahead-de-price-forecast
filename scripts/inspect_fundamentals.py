"""Look closer at gaps in the downloaded fundamentals: which hours are missing, and when."""

import pandas as pd

from dayahead.config import FUNDAMENTALS_PATH, LOCAL_TZ, RAW_WIND_SOLAR_PATH

hourly = pd.read_parquet(FUNDAMENTALS_PATH).tz_convert(LOCAL_TZ)

print("--- missing hours per column (local time) ---")
for column in hourly.columns:
    series = hourly[column]
    missing = series[series.isna()]
    print(f"\n{column}: {len(missing)} h")
    for day, hours in missing.groupby(missing.index.date):
        first, last = hours.index.min(), hours.index.max()
        print(f"  {day}: {len(hours)} h, from {first:%H:%M} to {last:%H:%M}")

print("\n--- raw wind and solar rows around today (non-missing values per column) ---")
raw = pd.read_parquet(RAW_WIND_SOLAR_PATH).tz_convert(LOCAL_TZ)
today = pd.Timestamp.now(tz=LOCAL_TZ).normalize()
for offset in (-1, 0, 1):
    day = (today + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
    try:
        part = raw.loc[day]
    except KeyError:
        print(f"{day}: no rows")
        continue
    print(f"{day}: {len(part)} rows | non-missing: {part.notna().sum().to_dict()}")
