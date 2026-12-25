"""Update all data sources by the same rules, one failure never stopping the others."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

from dayahead import config, data, monitoring, sources, storage
from dayahead.config import LOCAL_TZ

OVERLAP_DAYS = 7     # downloaded again every time, to catch corrections


@dataclass
class Source:
    name: str
    path: Path
    columns: list[str]
    fetch: Callable[[str, str], pd.DataFrame]   # (start, end exclusive) -> new rows
    history_start: str
    required: bool = True        # without it the main model cannot run
    snapshot: bool = False       # keep what was known about tomorrow at the time of the run


def _co2(start: str, end: str) -> pd.DataFrame:
    return sources.fetch_co2(int(start[:4]), pd.Timestamp.now(tz=LOCAL_TZ).year).to_frame()


def default_sources() -> list[Source]:
    return [
        Source("prices", config.RAW_PRICES_PATH, ["price_eur_mwh"],
               lambda s, e: data.fetch_day_ahead_prices(s, e).to_frame(), config.HISTORY_START),
        Source("load", config.RAW_LOAD_PATH, ["load_forecast_mw"],
               lambda s, e: data.fetch_load_forecast(s, e).to_frame(), config.HISTORY_START,
               snapshot=True),
        Source("wind_solar", config.RAW_WIND_SOLAR_PATH, list(data.WIND_SOLAR_COLUMNS.values()),
               data.fetch_wind_solar_forecast, config.HISTORY_START, snapshot=True),
        Source("ttf", sources.FUELS_PATH, ["ttf"],
               lambda s, e: sources.fetch_ttf(s).to_frame(), "2018-11-01", required=False),
        Source("co2", sources.FUELS_PATH, ["co2"], _co2, "2018-01-01", required=False),
    ]


def start_date(cached: pd.DataFrame | None, source: Source, full: bool) -> str:
    """Full history for a new cache, otherwise a few days before the last stored value."""
    if full or cached is None or not set(source.columns) <= set(cached.columns):
        return source.history_start
    last_values = [cached[c].last_valid_index() for c in source.columns]
    if any(value is None for value in last_values):
        return source.history_start
    start = min(last_values) - pd.Timedelta(days=OVERLAP_DAYS)
    return start.strftime("%Y-%m-%d")


def save_snapshot(new: pd.DataFrame, name: str, folder: Path, now: pd.Timestamp) -> int:
    """Store tomorrow's rows as they look now and log how many there were (also zero)."""
    tomorrow = (now.tz_convert(LOCAL_TZ) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hours = data.day_hours(tomorrow)
    rows = new[(new.index >= hours[0]) & (new.index < hours[-1] + pd.Timedelta(hours=1))]
    rows = rows.dropna(how="all")
    folder.mkdir(parents=True, exist_ok=True)
    if len(rows):
        storage.write(rows, folder / name / f"{tomorrow}_{now:%Y%m%dT%H%M}Z.parquet")
    log = folder / "log.csv"
    line = pd.DataFrame(
        [{"checked_at_utc": f"{now:%Y-%m-%d %H:%M}", "source": name,
          "delivery_day": tomorrow, "rows": len(rows)}]
    )
    line.to_csv(log, mode="a", header=not log.exists(), index=False)
    return len(rows)


def last_date(source: Source) -> str:
    """Last local date with a stored value, "-" if there is none or the cache cannot be read."""
    try:
        stored = storage.read(source.path)
        last = stored[source.columns].dropna(how="all").index.max()
        if last.tzinfo:
            last = last.tz_convert(LOCAL_TZ)
        return f"{last:%Y-%m-%d}"
    except Exception:
        return "-"


def update(source: Source, snapshot_dir: Path, full: bool, now: pd.Timestamp) -> dict:
    result = {"source": source.name, "required": source.required, "last date": "-",
              "new rows": 0, "tomorrow rows": "-", "status": "OK", "message": ""}
    try:
        cached = storage.read(source.path)
        start = start_date(cached, source, full)
        end = (now.tz_convert(LOCAL_TZ) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        try:
            new = source.fetch(start, end)
        except NoMatchingDataError:
            new = pd.DataFrame()
        if new.empty:
            result["status"] = "NO DATA"
        else:
            merged = storage.merge(cached, new)
            old_count = 0 if cached is None else int(
                cached.reindex(columns=source.columns).notna().any(axis=1).sum()
            )
            result["new rows"] = int(merged[source.columns].notna().any(axis=1).sum()) - old_count
            storage.write(merged, source.path)
            if source.snapshot:
                result["tomorrow rows"] = save_snapshot(new, source.name, snapshot_dir, now)
    except Exception as error:   # any source may fail in its own way; the rest must still run
        result["status"] = "ERROR"
        result["message"] = monitoring.redact(f"{type(error).__name__}: {error}")
    result["last date"] = last_date(source)     # of the cache, also after a failure
    return result


def build_hourly() -> None:
    """Rebuild the hourly files the models read from the raw caches."""
    prices = storage.read(config.RAW_PRICES_PATH)
    if prices is not None:
        storage.write(data.to_hourly(prices), config.PRICES_PATH)
    load = storage.read(config.RAW_LOAD_PATH)
    wind_solar = storage.read(config.RAW_WIND_SOLAR_PATH)
    if load is not None and wind_solar is not None:
        hourly = pd.concat([data.to_hourly(load), data.to_hourly(wind_solar)], axis=1)
        storage.write(hourly, config.FUNDAMENTALS_PATH)
