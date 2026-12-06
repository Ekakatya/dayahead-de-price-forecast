"""Quick look at the downloaded history: gaps, extremes, resolution switch."""

import pandas as pd

from dayahead.config import LOCAL_TZ, PRICES_PATH, RAW_PRICES_PATH

hourly = pd.read_parquet(PRICES_PATH)["price_eur_mwh"].tz_convert(LOCAL_TZ)
raw = pd.read_parquet(RAW_PRICES_PATH)["price_eur_mwh"].tz_convert(LOCAL_TZ)

print("--- missing hours by local date ---")
missing = hourly[hourly.isna()]
print(missing.groupby(missing.index.date).size())

print("\n--- 5 highest hourly prices ---")
print(hourly.nlargest(5))

print("\n--- 5 lowest hourly prices ---")
print(hourly.nsmallest(5))

print("\n--- negative hours ---")
print(int((hourly < 0).sum()), "of", len(hourly))

print("\n--- first 15-minute interval in raw data ---")
step = raw.index.to_series().diff()
print(step[step == pd.Timedelta("15min")].index.min())

print("\n--- mean price by year ---")
print(hourly.groupby(hourly.index.year).mean().round(1))
