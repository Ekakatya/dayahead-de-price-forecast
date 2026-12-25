"""Record what ENTSO-E shows for tomorrow right now (load, wind and solar forecasts).

Needs no history, only ENTSOE_TOKEN. Writes into local_data/snapshots/.
"""

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

from dayahead import data
from dayahead.config import LOCAL_DATA_DIR, LOCAL_TZ
from dayahead.pipeline import save_snapshot

now = pd.Timestamp.now(tz="UTC")
today = now.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
start = f"{today + pd.Timedelta(days=1):%Y-%m-%d}"
end = f"{today + pd.Timedelta(days=2):%Y-%m-%d}"
fetchers = {
    "load": lambda: data.fetch_load_forecast(start, end).to_frame(),
    "wind_solar": lambda: data.fetch_wind_solar_forecast(start, end),
}

print(f"### Forecasts for {start}, checked {now:%Y-%m-%d %H:%M} UTC\n")
for name, fetch in fetchers.items():
    try:
        frame = fetch()
    except NoMatchingDataError:       # not published yet; other errors fail the run
        frame = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    rows = save_snapshot(frame, name, LOCAL_DATA_DIR / "snapshots", now)
    columns = frame.dropna(axis=1, how="all").columns.tolist()
    print(f"- {name}: {rows} rows, columns: {', '.join(columns) or 'none'}")
