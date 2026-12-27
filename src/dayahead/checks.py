"""Validation checks per day: data quality (raw caches) and implementation (live/ files).

Every row: day, block, test, source, status (PASS / WARN / FAIL), value, detail.
The thresholds are set here, in one place.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.final import BEFORE
from dayahead.inputs import read_inputs
from dayahead.live import Q_COLUMNS, read_journal, train_cutoff

DAYS = 90
HOURLY = {"prices": 0, "load": 1, "wind_solar": 1}     # last day to check, counted from today
FRESHNESS = {"ttf": (4, 10), "co2": (7, 35)}           # age in days: PASS up to, FAIL above
NIGHT_HOURS = (23, 0, 1, 2, 3)


def _row(day, block, test, source, status, value, detail):
    return {"day": day, "block": block, "test": test, "source": source, "status": status,
            "value": value, "detail": detail}


def _level(value: float, passed: float, warned: float) -> str:
    return "PASS" if value <= passed else "WARN" if value <= warned else "FAIL"


def _longest_run(series: pd.Series) -> tuple[float, float, pd.Timestamp | None]:
    """(hours, value, start) of the longest repetition of one non-zero value."""
    values = series.dropna()
    values = values[values != 0]
    if values.empty:
        return 0.0, np.nan, None
    step = values.index.to_series().diff().median()
    step = pd.Timedelta(minutes=15) if pd.isna(step) else step
    new_run = (values != values.shift()) | (values.index.to_series().diff() != step)
    groups = values.groupby(new_run.cumsum())
    size = groups.size()
    best = size.idxmax()
    run = groups.get_group(best)
    return size[best] * step / pd.Timedelta(hours=1), run.iloc[0], run.index[0]


def _local(time) -> str:
    return f"{time.tz_convert(LOCAL_TZ):%H:%M}"


def hourly_checks(source: str, frame: pd.DataFrame, day: str) -> list[dict]:
    hours = day_hours(day)
    start, end = hours[0], hours[-1] + pd.Timedelta(hours=1)
    part = frame[(frame.index >= start) & (frame.index < end)]
    rows = []

    def add(test, status, value, detail):
        rows.append(_row(day, "data", test, source, status, value, detail))

    # completeness: the worst column counts
    per_column = []
    for column in frame:
        counts = part[column].dropna().resample("1h").count().reindex(hours, fill_value=0)
        per_hour = int(counts.max()) or 4
        expected = per_hour * len(hours)
        got = int(counts.clip(upper=per_hour).sum())
        lost = counts[counts < per_hour]
        per_column.append((100 * got / expected, column, got, expected, lost))
    share, column, got, expected, lost = min(per_column, key=lambda item: item[0])
    detail = f"{column}: {got} of {expected} values"
    if len(lost):
        detail += f", gaps {_local(lost.index[0])}-{_local(lost.index[-1])}"
    add("completeness", "PASS" if share == 100 else "WARN" if share >= 95 else "FAIL",
        f"{share:.1f}%", detail)
    if part.dropna(how="all").empty:
        return rows

    repeated = part.index.duplicated(keep=False)
    conflicting = int(part[repeated].groupby(level=0).nunique().gt(1).any(axis=1).sum())
    off_grid = int(((part.index.minute % 15 != 0) | (part.index.second != 0)).sum())
    status = "FAIL" if conflicting or off_grid else "WARN" if repeated.any() else "PASS"
    add("duplicates and time grid", status, int(repeated.sum()) + off_grid,
        f"{int(repeated.sum())} duplicated, {conflicting} conflicting, {off_grid} off grid")

    if source == "prices":
        bad = part[(part < -500) | (part > 4000)].stack().dropna()
        status = "WARN" if len(bad) else "PASS"
    elif source == "load":
        bad = part[part <= 0].stack().dropna()
        status = "FAIL" if len(bad) else "PASS"
    else:
        bad = part[part < 0].stack().dropna()
        status = "FAIL" if len(bad) else "PASS"
        if status == "PASS" and "solar_mw" in part:
            night = part.index.tz_convert(LOCAL_TZ).hour.isin(NIGHT_HOURS)
            bad = part.loc[night & (part["solar_mw"] > 50), ["solar_mw"]].stack().dropna()
            status = "WARN" if len(bad) else "PASS"
    detail = f"0 violations in {int(part.count().sum())} values"
    if len(bad):
        worst = bad.abs().idxmax()
        detail = f"{len(bad)} violations, e.g. {worst[1]} {bad[worst]:.0f} at {_local(worst[0])}"
    add("physical bounds", status, len(bad), detail)

    runs = [(*_longest_run(part[c]), c) for c in part]
    length, value, since, column = max(runs, key=lambda item: item[0])
    detail = "no repeated values" if since is None else (
        f"{column}: {value:.0f} repeated {length:g} h from {_local(since)}")
    add("stuck values", "PASS" if length < 6 else "WARN" if length <= 12 else "FAIL",
        f"{length:g} h", detail)

    if source == "load":
        week = frame[(frame.index >= start - pd.Timedelta(days=7))
                     & (frame.index < end - pd.Timedelta(days=7))]
        if not week.dropna().empty:
            now, before = part.iloc[:, 0].mean(), week.iloc[:, 0].mean()
            change = 100 * (now / before - 1)
            add("jump against last week", _level(abs(change), 15, 30), f"{change:+.1f}%",
                f"daily mean {now:.0f} MW, a week earlier {before:.0f} MW")
    return rows


def freshness_check(source: str, series: pd.Series, day: str) -> dict:
    known = series.dropna()
    known = known[known.index < pd.Timestamp(day)]
    if known.empty:
        return _row(day, "data", "freshness", source, "FAIL", "-", "no value before this day")
    age = (pd.Timestamp(day) - known.index.max()).days
    passed, warned = FRESHNESS[source]
    return _row(day, "data", "freshness", source, _level(age, passed, warned), f"{age} d",
                f"last value {known.index.max():%Y-%m-%d}, limit {warned} days")


def revision_checks(inputs: pd.DataFrame) -> list[dict]:
    """How much the provider changed values after we had first seen them."""
    if inputs.empty:
        return []
    ordered = inputs.sort_values("run_at", kind="stable")
    values = ordered.groupby(["series", "time_utc"])["value"].agg(["first", "last", "nunique"])
    values = values.reset_index()
    times = pd.to_datetime(values["time_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
    values["day"] = times.dt.strftime("%Y-%m-%d")
    rows = []
    for (series, day), group in values.groupby(["series", "day"]):
        if series.startswith("price"):
            continue
        change = (group["last"] - group["first"]).abs()
        share = 100 * change.sum() / max(group["first"].abs().sum(), 1e-9)
        limit = 5 if series.startswith("load") else 20
        rows.append(_row(day, "data", "revisions", series, "PASS" if share <= limit else "WARN",
                         f"{share:.1f}%", f"{int((group['nunique'] > 1).sum())} values changed, "
                         f"largest {change.max():.0f} MW"))
    return rows


def data_checks(frames: dict, fuels: pd.DataFrame | None, today: pd.Timestamp,
                days: int = DAYS) -> list[dict]:
    """frames: raw cache per hourly source; today: local date of the check, without time zone."""
    rows = []
    first = today - pd.Timedelta(days=days - 1)
    for source, ahead in HOURLY.items():
        frame = frames.get(source)
        if frame is not None:
            for day in pd.date_range(first, today + pd.Timedelta(days=ahead)):
                rows += hourly_checks(source, frame, f"{day:%Y-%m-%d}")
    for source in FRESHNESS:
        if fuels is not None and source in fuels:
            for day in pd.date_range(first, today):
                rows.append(freshness_check(source, fuels[source], f"{day:%Y-%m-%d}"))
    return rows


def implementation_checks(folder: Path) -> list[dict]:
    """The issued forecasts (final.csv) against the journal, per delivery day and line."""
    path = folder / "final.csv"
    if not path.exists():
        return []
    final = pd.read_csv(path)
    final["hour_utc"] = pd.to_datetime(final["hour_utc"], utc=True)
    journal = read_journal(folder / "journal")
    journal = journal[journal["kind"] == "live"]
    versions_path = folder / "versions.csv"
    versions = pd.read_csv(versions_path) if versions_path.exists() else pd.DataFrame()
    rows = []
    for day in sorted(final["delivery_day"].unique()):
        for line, variants in BEFORE.items():
            own = final[(final["delivery_day"] == day) & (final["model"] == line)]

            def add(test, status, value, detail, day=day, line=line):
                rows.append(_row(day, "implementation", test, line, status, value, detail))

            expected = len(day_hours(day))
            complete = int(own[Q_COLUMNS].notna().all(axis=1).sum())
            add("all hours forecast", "PASS" if complete == expected else "FAIL",
                f"{complete}/{expected}", "no forecast" if own.empty else "hours with quantiles")
            if own.empty:
                continue
            variant = own["variant"].iloc[0]

            crossing = float((-own[Q_COLUMNS].diff(axis=1).iloc[:, 1:]).max().max())
            crossing = max(crossing, 0.0)
            add("quantile order", "PASS" if crossing == 0 else _level(crossing, 0.01, 0.01),
                f"{crossing:.3f}", "largest crossing, EUR/MWh")

            issued = pd.Timestamp(own["issued_at_utc"].max(), tz="UTC").tz_convert(LOCAL_TZ)
            deadline = (pd.Timestamp(day) - pd.Timedelta(hours=12)).tz_localize(LOCAL_TZ)
            status = ("PASS" if issued < deadline - pd.Timedelta(minutes=30)
                      else "WARN" if issued < deadline else "FAIL")
            add("made in time", status, f"{issued:%d.%m %H:%M}",
                f"deadline {deadline:%d.%m %H:%M}")

            stored = journal[(journal["delivery_day"] == day) & (journal["model"] == variant)]
            joined = own.set_index("hour_utc")["q50"].sub(stored.set_index("hour_utc")["q50"])
            same = len(stored) == len(own) and bool((joined.abs() < 0.002).all())
            add("final equals journal", "PASS" if same else "FAIL", variant,
                "medians identical" if same else "final.csv differs from the journal")

            in_time = set(journal.loc[(journal["delivery_day"] == day)
                                      & journal["on_time"].astype(bool), "model"])
            better = [v for v in variants[:variants.index(variant)] if v in in_time]
            status = "FAIL" if better else "PASS" if variant == variants[0] else "WARN"
            add("variant choice", status, variant,
                f"not used although in time: {better[0]}" if better else
                "best variant" if status == "PASS" else "fallback variant")

            if variant.startswith("lgbm") and not versions.empty:
                match = versions[(versions["delivery_day"] == day)
                                 & (versions["model"] == variant)]
                if len(match):
                    trained, wanted = str(match["trained_up_to"].iloc[0]), train_cutoff(day)
                    status = ("PASS" if trained == wanted
                              else "WARN" if trained < wanted else "FAIL")
                    add("training date", status, trained, f"expected {wanted}")
    return rows


def all_checks(folder: Path, frames: dict, fuels, today: pd.Timestamp) -> pd.DataFrame:
    rows = data_checks(frames, fuels, today)
    rows += revision_checks(read_inputs(folder / "inputs"))
    rows += implementation_checks(folder)
    return pd.DataFrame(rows)


def archive(checks: pd.DataFrame, path: Path) -> None:
    """Keep the latest result per day, test and source in live/checks.csv."""
    if checks.empty:
        return
    keys = ["day", "block", "test", "source"]
    if path.exists():
        checks = pd.concat([pd.read_csv(path), checks], ignore_index=True)
    checks.drop_duplicates(keys, keep="last").sort_values(keys).to_csv(path, index=False)
