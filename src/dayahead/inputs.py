"""Keep what was known at every run: live/inputs/ (values) and live/versions.csv (models).

A value is written when it is seen for the first time or when it has changed since, so revisions
by the data provider stay visible without storing the same numbers every run. Gas and carbon
values are not stored (public repository), only the date of the value that was used.
"""

import os
from pathlib import Path

import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours

COLUMNS = ["run_at", "series", "time_utc", "value"]


def read_inputs(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def known_at(folder: Path, run_at: str) -> pd.DataFrame:
    """The inputs as they were known at a run: time x series."""
    stored = read_inputs(folder)
    stored = stored[stored["run_at"] <= run_at].sort_values("run_at", kind="stable")
    latest = stored.drop_duplicates(["series", "time_utc"], keep="last")
    return latest.pivot(index="time_utc", columns="series", values="value")


def _window(frame: pd.DataFrame, first_day: str, last_day: str) -> pd.DataFrame:
    start = day_hours(first_day)[0]
    end = day_hours(last_day)[-1] + pd.Timedelta(hours=1)
    return frame[(frame.index >= start) & (frame.index < end)]


def save_inputs(folder: Path, frames: dict, run_at: pd.Timestamp) -> int:
    """frames: raw caches by source (None if missing). Returns the number of rows written.

    Kept: the forecasts for tomorrow (delivery day) and the prices of today and tomorrow.
    """
    today = run_at.tz_convert(LOCAL_TZ)
    tomorrow = f"{today + pd.Timedelta(days=1):%Y-%m-%d}"
    parts = []
    for source, frame in frames.items():
        if frame is None:
            continue
        first = f"{today:%Y-%m-%d}" if source == "prices" else tomorrow
        values = _window(frame, first, tomorrow).stack().dropna()
        if values.empty:
            continue
        values.index.names = ["time_utc", "series"]
        parts.append(values.rename("value").reset_index())
    if not parts:
        return 0

    new = pd.concat(parts, ignore_index=True)
    new["time_utc"] = new["time_utc"].dt.strftime("%Y-%m-%d %H:%M")
    new["value"] = new["value"].astype(float).round(3)
    new.insert(0, "run_at", f"{run_at:%Y-%m-%d %H:%M}")

    old = read_inputs(folder).drop_duplicates(["series", "time_utc"], keep="last")
    if len(old):
        merged = new.merge(old[["series", "time_utc", "value"]], how="left",
                           on=["series", "time_utc"], suffixes=("", "_old"))
        new = merged.loc[merged["value"] != merged["value_old"], COLUMNS]
    if new.empty:
        return 0
    path = folder / f"{run_at:%Y-%m}.csv"
    folder.mkdir(parents=True, exist_ok=True)
    new[COLUMNS].to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(new)


def save_versions(path: Path, run_at: pd.Timestamp, delivery: str, statuses: dict,
                  cutoffs: dict, fuels: pd.DataFrame, commit: str) -> None:
    """One row per model stored in this run: code, training data and fuel dates behind it."""
    today = run_at.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    used = {}
    for column in ("ttf", "co2"):
        known = fuels[column].dropna()
        known = known[known.index < today]
        used[f"{column}_date"] = f"{known.index.max():%Y-%m-%d}" if len(known) else ""
    rows = [
        {"run_at": f"{run_at:%Y-%m-%d %H:%M}", "delivery_day": delivery, "model": model,
         "commit": os.environ.get("GITHUB_SHA", commit)[:7],
         "trained_up_to": cutoffs.get(model, ""), **used}
        for model, status in statuses.items() if status.startswith("stored")
    ]
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
