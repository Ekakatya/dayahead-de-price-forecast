"""Own forecast of wind and solar from weather forecasts (Open-Meteo, ICON-EU).

The target is what the grid operators will publish in ENTSO-E (not the actual generation),
because the price models are trained on that.

Leakage: for evaluation only forecasts made 48 hours before each hour are used (previous_day2).
24 hours would not do: for an evening hour of the delivery day it was made after the auction.
The training years have only the stitched short-range archive; it is more accurate than a real
forecast, so it is used for training, never for evaluation.
"""

import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import requests

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours

HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAND = [(54.5, 9.2), (53.4, 7.7), (52.9, 9.5), (53.6, 12.0), (52.5, 13.5), (51.9, 13.0),
        (52.0, 11.6), (51.1, 10.8), (51.6, 7.5), (50.6, 9.3), (50.0, 7.4), (51.2, 13.3),
        (48.8, 9.5), (49.8, 11.0), (48.5, 11.8), (48.1, 10.5)]
SEA = [(54.0, 6.5), (54.5, 7.2), (55.0, 6.0), (54.8, 13.7)]
POINTS = LAND + SEA
VARIABLES = ["wind_speed_80m", "wind_speed_120m", "shortwave_radiation", "temperature_2m"]
TARGETS = ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]


def _request(url: str, params: dict) -> list:
    for _ in range(6):
        response = requests.get(url, params=params, timeout=120)
        if response.status_code != 429:          # 429: the free limit per minute or hour
            break
        print("  rate limit, waiting 70 s ...", flush=True)
        time.sleep(70)
    if not response.ok:
        raise RuntimeError(f"Open-Meteo {response.status_code}: {response.text[:300]}")
    payload = response.json()
    return payload if isinstance(payload, list) else [payload]


def fetch(start: str, end: str, lead_days: int | None = None, model: str = "icon_eu",
          url: str | None = None):
    """Hourly UTC table `<variable>_<point number>`. lead_days None = short-range archive."""
    suffix = "" if lead_days is None else f"_previous_day{lead_days}"
    payload = _request(url or (HISTORY_URL if lead_days is None else PREVIOUS_URL), {
        "latitude": ",".join(str(p[0]) for p in POINTS),
        "longitude": ",".join(str(p[1]) for p in POINTS),
        "start_date": start, "end_date": end, "models": model,
        "hourly": ",".join(v + suffix for v in VARIABLES),
        "wind_speed_unit": "ms", "timezone": "GMT",
    })
    if len(payload) != len(POINTS):
        raise RuntimeError(f"expected {len(POINTS)} locations, got {len(payload)}")
    columns = {}
    for number, location in enumerate(payload):
        hourly = location["hourly"]
        index = pd.DatetimeIndex(pd.to_datetime(hourly["time"], utc=True))
        for variable in VARIABLES:
            columns[f"{variable}_{number}"] = pd.Series(
                hourly[variable + suffix], index=index, dtype=float)
    return pd.DataFrame(columns)


def download(start: str, end: str, lead_days: int | None, folder: Path,
             model: str = "icon_eu") -> pd.DataFrame:
    """Quarter by quarter, each cached, so that an interrupted run continues."""
    parts = []
    first = pd.Timestamp(start)
    while first <= pd.Timestamp(end):
        last = min(first + pd.offsets.QuarterEnd(0), pd.Timestamp(end))
        path = folder / f"{model}_{lead_days}_{first:%Y%m%d}_{last:%Y%m%d}.parquet"
        if not path.exists():
            print(f"  weather {first:%Y-%m-%d} - {last:%Y-%m-%d} ...", flush=True)
            part = fetch(f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}", lead_days, model)
            empty = part.columns[part.isna().mean() > 0.5]
            if len(empty):      # the API answers 200 with empty values for data it lacks
                raise RuntimeError(f"mostly empty: {', '.join(empty[:5])} (model {model})")
            folder.mkdir(parents=True, exist_ok=True)
            part.to_parquet(path)
            time.sleep(15)
        parts.append(pd.read_parquet(path))
        first = last + pd.Timedelta(days=1)
    return pd.concat(parts)


LIVE_URL = "https://api.open-meteo.com/v1/forecast"


def latest(start: str, end: str, model: str = "icon_eu") -> pd.DataFrame:
    """The newest weather forecast there is now, for the live run."""
    return fetch(start, end, None, model, url=LIVE_URL)


def own_forecast(generation: pd.DataFrame, today: pd.Timestamp, folder: Path) -> pd.DataFrame:
    """Wind and solar from weather: past days from the 48 h old runs, tomorrow from the newest.

    generation: the published forecasts. today: local date without time zone.
    """
    day = pd.Timedelta(days=1)
    train = download("2022-12-01", f"{today - day:%Y-%m-%d}", None, folder)
    models = fit(train, generation)
    past = download(f"{today - 100 * day:%Y-%m-%d}", f"{today:%Y-%m-%d}", 2, folder)
    newest = latest(f"{today:%Y-%m-%d}", f"{today + day:%Y-%m-%d}")
    # the newest run is used only for the delivery day, never for the past
    delivery = newest[newest.index >= day_hours(f"{today + day:%Y-%m-%d}")[0]]
    table = pd.concat([past[past.index < delivery.index.min()], delivery])
    return predict(models, table, generation)


def capacity(series: pd.Series) -> pd.Series:
    """Largest value of the last 365 days, ending two days earlier: the fleet keeps growing."""
    return series.rolling("365D", min_periods=24 * 30).max().shift(48, freq="h").reindex(
        series.index)


def features(weather: pd.DataFrame, target: str) -> pd.DataFrame:
    if target == "solar_mw":
        points = range(len(LAND))
        names = ["shortwave_radiation", "temperature_2m"]
    else:
        points = range(len(LAND), len(POINTS)) if target == "wind_offshore_mw" else range(
            len(LAND))
        names = ["wind_speed_80m", "wind_speed_120m"]
    table = {}
    for name in names:
        values = weather[[f"{name}_{p}" for p in points]]
        table |= {column: values[column] for column in values}
        table[f"{name}_mean"] = values.mean(axis=1)
        if name.startswith("wind"):
            table[f"{name}_cube"] = (values ** 3).mean(axis=1)
    local = weather.index.tz_convert(LOCAL_TZ)
    table["hour"] = pd.Series(local.hour, index=weather.index)
    table["day_of_year"] = pd.Series(local.day_of_year, index=weather.index)
    return pd.DataFrame(table)


def fit(weather: pd.DataFrame, generation: pd.DataFrame) -> dict:
    """One model per series, on the share of the capacity."""
    models = {}
    for target in TARGETS:
        share = (generation[target] / capacity(generation[target])).reindex(weather.index)
        rows = features(weather, target)
        known = share.notna() & rows.notna().all(axis=1)
        model = lgb.LGBMRegressor(objective="mae", n_estimators=600, learning_rate=0.03,
                                  num_leaves=31, min_child_samples=50, verbose=-1)
        models[target] = model.fit(rows[known], share[known])
    return models


def predict(models: dict, weather: pd.DataFrame, generation: pd.DataFrame) -> pd.DataFrame:
    """generation: the published history; only its capacity (older values) is used."""
    result = {}
    for target, model in models.items():
        history = generation[target].reindex(generation.index.union(weather.index))
        scale = capacity(history).reindex(weather.index)
        values = pd.Series(model.predict(features(weather, target)), index=weather.index)
        values = values.clip(lower=0) * scale
        result[target] = values.where(features(weather, target).notna().all(axis=1))
    return pd.DataFrame(result)
