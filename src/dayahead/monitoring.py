"""Data quality checks: every source gets OK, WARN or FAIL on the day the forecast is issued (D).

Hourly series are checked on their RAW values, so an hour with 1 of 4 quarter-hours is noticed.
Gas and carbon are not traded every day, so for them the age of the last value counts.
"""

import re

import pandas as pd

from dayahead import data
from dayahead.config import LOCAL_TZ
from dayahead.sources import MAX_AGE_DAYS

WINDOW_DAYS = 30
TTF_JUMP = 0.20          # a larger move from one close to the next is only a warning

# source -> the day that must be complete, counted from D
HOURLY_SOURCES = {"prices": 0, "load": 1, "wind_solar": 1}


def redact(text: str) -> str:
    """Remove the ENTSO-E token, which request errors carry inside the URL."""
    return re.sub(r"(securityToken=)[^&\s]+", r"\1***", text)


def hour_gaps(raw: pd.Series, start: str, end: str) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(missing hours, incomplete hours) of the local days start..end, both included."""
    grid = pd.date_range(data.day_hours(start)[0], data.day_hours(end)[-1], freq="h")
    counts = raw.dropna().resample("1h").count().reindex(grid, fill_value=0)
    # the resolution changed over the years, so a day is compared with its own fullest hour
    expected = counts.groupby(grid.tz_convert(LOCAL_TZ).date).transform("max")
    return grid[counts == 0], grid[(counts > 0) & (counts < expected)]


def check_hourly(name: str, frame: pd.DataFrame | None, today: pd.Timestamp,
                 window_days: int = WINDOW_DAYS) -> dict:
    critical = today + pd.Timedelta(days=HOURLY_SOURCES[name])
    row = {"source": name, "last date": "-", "age, days": "-", "missing h": "-",
           "incomplete h": "-", "status": "FAIL", "note": "no data"}
    if frame is None or frame.dropna(how="all").empty:
        return row
    start = f"{critical - pd.Timedelta(days=window_days - 1):%Y-%m-%d}"
    end = f"{critical:%Y-%m-%d}"
    missing, incomplete = pd.DatetimeIndex([], tz="UTC"), pd.DatetimeIndex([], tz="UTC")
    for column in frame:
        gaps, partial = hour_gaps(frame[column], start, end)
        missing, incomplete = missing.union(gaps), incomplete.union(partial)
    critical_hours = data.day_hours(end)
    last = frame.dropna(how="all").index.max().tz_convert(LOCAL_TZ)
    row.update({"last date": f"{last:%Y-%m-%d}", "missing h": len(missing),
                "incomplete h": len(incomplete), "status": "OK", "note": ""})

    negative = name != "prices" and bool((frame.loc[critical_hours[0]:] < 0).any().any())
    zero_load = name == "load" and bool((frame.loc[critical_hours[0]:] == 0).any().any())
    lost = len(missing.intersection(critical_hours))
    if lost:
        row.update(status="FAIL", note=f"{lost} h missing on {end}")
    elif negative or zero_load:
        row.update(status="FAIL", note="impossible values")
    elif len(missing) or len(incomplete):
        row.update(status="WARN", note="gaps in the window")
    return row


def check_daily(name: str, series: pd.Series | None, today: pd.Timestamp) -> dict:
    """`ttf` or `co2`: indexed by date; only values dated before D may be used."""
    row = {"source": name, "last date": "-", "age, days": "-", "missing h": "-",
           "incomplete h": "-", "status": "FAIL", "note": "no data"}
    if series is None:
        return row
    known = series.dropna()
    known = known[known.index < today.tz_localize(None)]
    if known.empty:
        return row
    age = (today.tz_localize(None) - known.index[-1]).days
    row.update({"last date": f"{known.index[-1]:%Y-%m-%d}", "age, days": age,
                "status": "OK", "note": ""})
    if age > MAX_AGE_DAYS[name]:
        row.update(status="FAIL", note=f"older than {MAX_AGE_DAYS[name]} days")
    elif known.iloc[-1] <= 0:
        row.update(status="FAIL", note="price not positive")
    elif name == "ttf" and len(known) > 1 and abs(known.iloc[-1] / known.iloc[-2] - 1) > TTF_JUMP:
        row.update(status="WARN", note="large price jump")
    return row


def check(name: str, frame: pd.DataFrame | None, today: pd.Timestamp) -> dict:
    """today: local midnight of D, time-zone aware."""
    if name in HOURLY_SOURCES:
        return check_hourly(name, frame, today)
    series = None if frame is None or name not in frame else frame[name]
    return check_daily(name, series, today)


def as_markdown(rows: list[dict]) -> str:
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(row[c]) for c in columns) + " |" for row in rows]
    return "\n".join(lines)
