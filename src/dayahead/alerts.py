"""Alerts shown on the dashboard, derived from the files in live/.

An alert means: before the auction there was no forecast at all from LEAR and none from LightGBM,
in any variant. A fallback without wind and solar counts as a forecast; which variant was used is
shown with the errors. If only one of the two is missing, there is no alert.
"""

from pathlib import Path

import pandas as pd

from dayahead.config import LOCAL_TZ

LINES = ("LEAR", "LightGBM")
FIRST_DAY = "2026-12-29"   # first delivery day with scheduled morning runs
CHECK_FROM = 11.25         # tomorrow is judged after the 11:15 run


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build_alerts(folder: Path, now: pd.Timestamp) -> list[dict]:
    final, runs = _read(folder / "final.csv"), _read(folder / "runs.csv")
    local = now.tz_convert(LOCAL_TZ)
    today = local.tz_localize(None).normalize()
    last = today + pd.Timedelta(days=1 if local.hour + local.minute / 60 >= CHECK_FROM else 0)
    alerts = []
    for date in pd.date_range(FIRST_DAY, last):
        day = f"{date:%Y-%m-%d}"
        if not final.empty:
            own = final[(final["delivery_day"] == day) & final["model"].isin(LINES)]
            if own["on_time"].astype(bool).any():
                continue

        # the time and reason of the last attempt before the auction
        deadline = (date - pd.Timedelta(hours=12)).tz_localize(LOCAL_TZ)
        time, reason = f"{deadline:%d.%m %H:%M}", "no run before the auction"
        if not runs.empty:
            started = pd.to_datetime(runs["run_at"], utc=True)
            tried = runs[(runs["delivery_day"] == day) & (started < deadline)]
            if len(tried):
                latest = tried[tried["run_at"] == tried["run_at"].max()]
                stamp = pd.Timestamp(latest["run_at"].iloc[0], tz="UTC").tz_convert(LOCAL_TZ)
                time = f"{stamp:%d.%m %H:%M}"
                problems = latest[latest["model"].str.startswith(("lear", "lgbm"))
                                  & latest["status"].str.startswith(("skipped", "failed"))]
                reason = "; ".join(
                    f"{row.model}: {row.status}" for row in problems.itertuples()
                ) or "the run stored no forecast"
        alerts.append({"time (Germany)": time, "delivery day": day,
                       "alert": "no LEAR and no LightGBM forecast", "reason": reason})
    return alerts[::-1]
