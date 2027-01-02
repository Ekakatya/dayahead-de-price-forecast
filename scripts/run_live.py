"""Update the data, forecast tomorrow with every model that can run now, score the past.

Usage: python scripts/run_live.py

Writes live/ (journal, scores.csv, README.md, last_day.png). The first run takes long: it trains
the weekly models and fills the last 90 days that the calibration needs.
"""

import sys

import numpy as np
import pandas as pd

from dayahead import checks, monitoring, pipeline, sources, storage, weather
from dayahead.config import (
    FUNDAMENTALS_PATH,
    LOCAL_DATA_DIR,
    LOCAL_TZ,
    PRICES_PATH,
    RAW_LOAD_PATH,
    RAW_PRICES_PATH,
    RAW_WIND_SOLAR_PATH,
    ROOT,
)
from dayahead.data import day_hours
from dayahead.experiments import current_commit
from dayahead.final import update_final
from dayahead.inputs import save_inputs, save_versions
from dayahead.live import LGBM_FEATURES, Live, train_cutoff
from dayahead.report import write_report

now = pd.Timestamp.now(tz="UTC")
today = now.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
delivery = f"{today + pd.Timedelta(days=1):%Y-%m-%d}"

print("Updating data ...", flush=True)
for source in pipeline.default_sources():
    result = pipeline.update(source, LOCAL_DATA_DIR / "snapshots", False, now)
    print(f"  {source.name}: {result['status']} {result['message']}", flush=True)
pipeline.build_hourly()
commit = current_commit()      # before this run changes files in live/

folder = ROOT / "live"
folder.mkdir(exist_ok=True)
checked = f"{now:%Y-%m-%d %H:%M}"


def append(name: str, rows: list[dict]) -> None:
    path = folder / name
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


# the state of the data at the time of this run, saved before any model can fail
quality = []
for source in pipeline.default_sources():
    cached = storage.read(source.path)
    frame = None
    if cached is not None and set(source.columns) <= set(cached.columns):
        frame = cached[source.columns]
    row = monitoring.check(source.name, frame, now.tz_convert(LOCAL_TZ).normalize())
    quality.append({"checked_at": checked, **row})
append("quality.csv", quality)
rows = save_inputs(folder / "inputs", {
    "prices": storage.read(RAW_PRICES_PATH),
    "load": storage.read(RAW_LOAD_PATH),
    "wind_solar": storage.read(RAW_WIND_SOLAR_PATH),
}, now)
print(f"Inputs: {rows} new or changed values stored", flush=True)

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
if prices.reindex(day_hours(f"{today:%Y-%m-%d}")).isna().any():
    sys.exit("Today's prices are incomplete, no forecast is made.")
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
fuels = storage.read(sources.FUELS_PATH)
if fuels is None:
    fuels = pd.DataFrame({"ttf": np.nan, "co2": np.nan}, index=pd.DatetimeIndex([today]))
fundamentals = sources.add_fuel_features(fundamentals, fuels.reindex(columns=["ttf", "co2"]))

# our own wind and solar forecast; without it everything else runs as before
own_wind = None
try:
    own_wind = weather.own_forecast(fundamentals, today, LOCAL_DATA_DIR / "weather")
    tomorrow = own_wind.rename(columns=lambda c: f"own_{c}")
    save_inputs(folder / "inputs", {"own": tomorrow}, now)
except Exception as error:
    print(f"Own wind and solar forecast failed: {type(error).__name__}: {error}", flush=True)

live = Live(prices, fundamentals, LOCAL_DATA_DIR / "live_models", folder / "journal",
            own_wind=own_wind)
print(f"Forecasting {delivery} ...", flush=True)
statuses = live.forecast(delivery, now, clock=lambda: pd.Timestamp.now(tz="UTC"))
for name, status in statuses.items():
    print(f"  {name}: {status}")
append("runs.csv", [{"run_at": checked, "delivery_day": delivery, "model": m, "status": s}
                    for m, s in statuses.items()])
cutoffs = {name: train_cutoff(delivery) for name in [*LGBM_FEATURES, "lgbm_own"]}
cutoffs |= {"lear": "refitted daily", "lear_nw": "refitted daily",
            "lear_own": "refitted daily"}
save_versions(folder / "versions.csv", now, delivery, statuses, cutoffs, fuels, commit)
update_final(live.journal, folder / "final.csv")
write_report(live.journal, prices, folder)
frames = {"prices": storage.read(RAW_PRICES_PATH), "load": storage.read(RAW_LOAD_PATH),
          "wind_solar": storage.read(RAW_WIND_SOLAR_PATH)}
checks.archive(checks.all_checks(folder, frames, storage.read(sources.FUELS_PATH), today),
               folder / "checks.csv")
print(f"Report: {folder / 'README.md'}")
sys.exit(1 if any(s.startswith("failed") for s in statuses.values()) else 0)
