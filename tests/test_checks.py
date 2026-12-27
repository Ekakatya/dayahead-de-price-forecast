import pandas as pd

from dayahead.checks import archive, freshness_check, hourly_checks, revision_checks
from dayahead.data import day_hours


def quarters(day, value=None, column="load_forecast_mw"):
    index = pd.date_range(day_hours(day)[0], day_hours(day)[-1] + pd.Timedelta(minutes=45),
                          freq="15min")
    values = range(1000, 1000 + len(index)) if value is None else value
    return pd.DataFrame({column: values}, index=index, dtype=float)


def results(frame, day="2024-03-10", source="load"):
    return {row["test"]: row for row in hourly_checks(source, frame, day)}


def test_clean_day_passes_everything():
    assert {r["status"] for r in results(quarters("2024-03-10")).values()} == {"PASS"}


def test_gaps_bounds_and_stuck_values_are_described():
    broken = quarters("2024-03-10").iloc[2:]
    rows = results(broken)
    assert (rows["completeness"]["status"], rows["completeness"]["value"]) == ("WARN", "97.9%")
    assert results(quarters("2024-03-10", -1.0))["physical bounds"]["status"] == "FAIL"
    assert results(quarters("2024-03-10", 500.0))["stuck values"]["status"] == "FAIL"
    assert results(quarters("2024-03-09"))["completeness"]["value"] == "0.0%"


def test_clock_change_day_is_complete():
    rows = results(quarters("2024-03-31"), "2024-03-31")
    assert rows["completeness"]["status"] == "PASS"


def test_freshness_counts_days_before_the_checked_day():
    series = pd.Series([80.0], index=pd.to_datetime(["2024-03-01"]))
    assert freshness_check("ttf", series, "2024-03-04")["status"] == "PASS"
    assert freshness_check("ttf", series, "2024-03-20")["status"] == "FAIL"


def test_revisions_and_archive(tmp_path):
    inputs = pd.DataFrame({"run_at": ["1", "2"], "series": "load_forecast_mw",
                           "time_utc": "2024-03-10 10:00", "value": [100.0, 120.0]})
    row = revision_checks(inputs)[0]
    assert (row["status"], row["value"]) == ("WARN", "20.0%")
    path = tmp_path / "checks.csv"
    archive(pd.DataFrame([row]), path)
    archive(pd.DataFrame([{**row, "status": "PASS"}]), path)
    assert pd.read_csv(path)["status"].tolist() == ["PASS"]
