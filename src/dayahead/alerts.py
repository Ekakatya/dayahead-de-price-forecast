"""Alerts shown on the dashboard, derived from the files in live/ (so none can be forgotten).

forecast missing: no forecast before the auction from LEAR or LightGBM for a delivery day.
model failed:     a model run ended with an error.
data missing:     prices or load failed their check at a run before the auction. Wind and solar
                  are left out: they are usually not published by then.
"""

from pathlib import Path

import pandas as pd

from dayahead.config import LOCAL_TZ

LINES = {"LEAR": "lear", "LightGBM": "lgbm"}
CHECK_FROM = 10.5      # tomorrow is judged from 10:30 German time on


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _local(column: pd.Series) -> pd.Series:
    return pd.to_datetime(column, utc=True).dt.tz_convert(LOCAL_TZ)


def build_alerts(folder: Path, now: pd.Timestamp) -> list[dict]:
    final, runs = _read(folder / "final.csv"), _read(folder / "runs.csv")
    quality = _read(folder / "quality.csv")
    local = now.tz_convert(LOCAL_TZ)
    today = local.tz_localize(None).normalize()
    alerts = []

    def add(day, kind, source, message):
        alerts.append({"delivery day": day, "alert": kind, "source": source, "message": message})

    if not final.empty:
        last = today + pd.Timedelta(days=1 if local.hour + local.minute / 60 >= CHECK_FROM else 0)
        for date in pd.date_range(final["delivery_day"].min(), last):
            day = f"{date:%Y-%m-%d}"
            for line, prefix in LINES.items():
                own = final[(final["delivery_day"] == day) & (final["model"] == line)]
                if len(own) and own["on_time"].astype(bool).all():
                    continue
                reason = "made after the auction" if len(own) else "no forecast at all"
                if not runs.empty:
                    tried = runs[(runs["delivery_day"] == day)
                                 & runs["model"].str.startswith(prefix)
                                 & runs["status"].str.startswith(("skipped", "failed"))]
                    if len(tried):
                        row = tried.iloc[0]
                        reason += f"; {row['model']}: {row['status']}"
                add(day, "forecast missing", line, reason)

    if not runs.empty:
        failed = runs[runs["status"].str.startswith("failed")]
        for row in failed.drop_duplicates(["delivery_day", "model"]).itertuples():
            add(row.delivery_day, "model failed", row.model, row.status)

    if not quality.empty:
        early = quality[(_local(quality["checked_at"]).dt.hour < 12)
                        & (quality["status"] == "FAIL")
                        & quality["source"].isin(["prices", "load"])].copy()
        if len(early):
            checked = _local(early["checked_at"])
            early["day"] = (checked + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
            for row in early.drop_duplicates(["day", "source"], keep="last").itertuples():
                add(row.day, "data missing", row.source,
                    f"{row.note} (checked {row.checked_at} UTC)")

    return sorted(alerts, key=lambda a: a["delivery day"], reverse=True)
