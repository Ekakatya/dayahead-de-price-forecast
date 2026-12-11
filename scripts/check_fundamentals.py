"""Explore what ENTSO-E returns for day-ahead load, wind and solar forecasts (DE_LU)."""

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

from dayahead.data import _client

client = _client()
ZONE = "DE_LU"
SOURCES = {
    "load forecast": client.query_load_forecast,
    "wind and solar forecast": client.query_wind_and_solar_forecast,
}

# 1) What does the data look like? (a day in the past)
start = pd.Timestamp("2026-12-02", tz="Europe/Berlin")
end = pd.Timestamp("2026-12-03", tz="Europe/Berlin")
for name, query in SOURCES.items():
    data = query(ZONE, start=start, end=end)
    step = data.index.to_series().diff().mode().iloc[0]
    print(f"--- {name} ---")
    print(f"type: {type(data).__name__} | rows: {len(data)} | step: {step}")
    print(data.head(6))
    print()

# 2) Is the forecast for TOMORROW already published right now?
now = pd.Timestamp.now(tz="Europe/Berlin")
tomorrow = now.normalize() + pd.Timedelta(days=1)
print(f"--- availability of forecasts for {tomorrow.date()} (checked at {now:%Y-%m-%d %H:%M}) ---")
for name, query in SOURCES.items():
    try:
        data = query(ZONE, start=tomorrow, end=tomorrow + pd.Timedelta(days=1))
        status = f"available, {len(data)} rows" if len(data) else "empty"
    except NoMatchingDataError:
        status = "not published yet"
    print(f"{name}: {status}")
