import pandas as pd
import pytest

from dayahead.data import to_hourly


@pytest.mark.parametrize("day, next_day, n_hours", [
    ("2026-03-29", "2026-03-30", 23),   # весна: часы вперёд
    ("2026-10-25", "2026-10-26", 25),   # осень: часы назад
    ("2026-06-15", "2026-06-16", 24),   # обычный день
])
def test_local_day_length(day, next_day, n_hours):
    idx = pd.date_range(
        pd.Timestamp(day, tz="Europe/Berlin"),
        pd.Timestamp(next_day, tz="Europe/Berlin"),
        freq="15min", inclusive="left",
    ).tz_convert("UTC")
    assert len(to_hourly(pd.Series(1.0, index=idx))) == n_hours

def test_to_hourly_mean():
    # 8 quarter-hours -> 2 hours; means computed by hand: (1+2+3+4)/4 and (5+6+7+8)/4
    idx = pd.date_range("2026-12-01", periods=8, freq="15min", tz="UTC")
    prices = pd.Series([1, 2, 3, 4, 5, 6, 7, 8], index=idx, dtype=float)
    hourly = to_hourly(prices)
    assert list(hourly) == [2.5, 6.5]

def test_missing_hour_stays_nan():
    idx = pd.DatetimeIndex(["2026-12-01 00:00", "2026-12-01 02:00"], tz="UTC")
    hourly = to_hourly(pd.Series([1.0, 3.0], index=idx))
    assert len(hourly) == 3
    assert hourly.isna().sum() == 1
