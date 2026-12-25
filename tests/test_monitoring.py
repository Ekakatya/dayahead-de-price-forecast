import pandas as pd

from dayahead.data import day_hours
from dayahead.monitoring import check, hour_gaps, redact

TODAY = pd.Timestamp("2026-12-25", tz="Europe/Berlin")


def quarters(first, last, column="load_forecast_mw"):
    index = pd.date_range(
        day_hours(first)[0], day_hours(last)[-1] + pd.Timedelta(minutes=45), freq="15min"
    )
    return pd.DataFrame({column: 1.0}, index=index)


def test_complete_data_is_ok():
    assert check("load", quarters("2026-11-01", "2026-12-26"), TODAY)["status"] == "OK"


def test_missing_tomorrow_fails():
    row = check("load", quarters("2026-11-01", "2026-12-25"), TODAY)
    assert (row["status"], row["missing h"]) == ("FAIL", 24)


def test_incomplete_hour_warns():
    frame = quarters("2026-11-01", "2026-12-26").drop(pd.Timestamp("2026-12-10 10:15", tz="UTC"))
    row = check("load", frame, TODAY)
    assert (row["status"], row["incomplete h"], row["missing h"]) == ("WARN", 1, 0)


def test_days_with_23_and_25_hours_have_no_gaps():
    for day in ("2026-03-29", "2026-10-25"):
        missing, incomplete = hour_gaps(quarters(day, day)["load_forecast_mw"], day, day)
        assert len(missing) == len(incomplete) == 0


def test_old_gas_price_fails_and_todays_value_does_not_count():
    fuels = pd.DataFrame(
        {"ttf": [40.0, 41.0]}, index=pd.to_datetime(["2026-12-01", "2026-12-25"])
    )
    row = check("ttf", fuels, TODAY)
    assert (row["status"], row["age, days"]) == ("FAIL", 24)


def test_token_is_removed_from_errors():
    assert redact("x?securityToken=abc-123&y=1") == "x?securityToken=***&y=1"
