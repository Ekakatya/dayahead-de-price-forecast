"""Time handling and data cleaning (data.py).

- hourly aggregation of quarter-hours (series and dataframes); missing hours stay NaN
- local day: 23 / 24 / 25 hours around DST changes, starts at local midnight
- normalisation of ENTSO-E columns for load, wind and solar forecasts
- gap detection: missing hours per local day, fully missing days, DST-aware,
  a dataframe hour counts as missing if any column is missing
- basic quality numbers: share of missing values, min / max, duplicated timestamps
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from dayahead.data import (
    _as_load_series,
    _as_wind_solar_frame,
    check_prices,
    day_hours,
    missing_hours_by_day,
    to_hourly,
)

# --- to_hourly ---


def test_to_hourly_mean():
    # 8 quarter-hours -> 2 hours; means by hand: (1+2+3+4)/4 and (5+6+7+8)/4
    idx = pd.date_range("2026-12-01", periods=8, freq="15min", tz="UTC")
    prices = pd.Series([1, 2, 3, 4, 5, 6, 7, 8], index=idx, dtype=float)
    assert list(to_hourly(prices)) == [2.5, 6.5]


def test_to_hourly_works_on_dataframes():
    idx = pd.date_range("2026-12-01", periods=8, freq="15min", tz="UTC")
    frame = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8], "b": 10}, index=idx).astype(float)
    hourly = to_hourly(frame)
    assert list(hourly.columns) == ["a", "b"]
    assert list(hourly["a"]) == [2.5, 6.5]
    assert list(hourly["b"]) == [10.0, 10.0]


def test_to_hourly_keeps_missing_hours_as_nan():
    # the data checks rely on gaps staying visible
    idx = pd.DatetimeIndex(["2026-12-01 00:00", "2026-12-01 02:00"], tz="UTC")
    hourly = to_hourly(pd.Series([1.0, 3.0], index=idx))
    assert len(hourly) == 3
    assert hourly.isna().sum() == 1


# --- day_hours: the hours of one local day ---


@pytest.mark.parametrize(
    "day, n_hours",
    [
        ("2026-03-29", 23),   # spring change
        ("2026-06-15", 24),   # ordinary day
        ("2026-10-25", 25),   # autumn change
    ],
)
def test_day_hours_length(day, n_hours):
    hours = day_hours(day)
    assert len(hours) == n_hours
    assert (hours.to_series().diff().dropna() == pd.Timedelta("1h")).all()


@pytest.mark.parametrize(
    "day, first_utc",
    [
        ("2026-12-01", "2026-11-30 23:00"),   # winter: UTC+1
        ("2026-06-15", "2026-06-14 22:00"),   # summer: UTC+2
    ],
)
def test_day_hours_start_at_local_midnight(day, first_utc):
    assert day_hours(day)[0] == pd.Timestamp(first_utc, tz="UTC")


# --- normalising what ENTSO-E returns ---


def test_load_forecast_is_normalised_to_a_named_series():
    idx = pd.date_range("2026-12-01", periods=2, freq="15min", tz="UTC")
    as_frame = pd.DataFrame({"Forecasted Load": [50000.0, 51000.0]}, index=idx)
    for data in (as_frame, as_frame["Forecasted Load"]):
        result = _as_load_series(data)
        assert result.name == "load_forecast_mw"
        assert list(result) == [50000.0, 51000.0]


def test_wind_solar_columns_are_renamed_and_missing_type_becomes_nan():
    idx = pd.date_range("2026-12-01", periods=1, freq="15min", tz="UTC")
    frame = pd.DataFrame({"Solar": [1.0], "Wind Onshore": [2.0]}, index=idx)   # no offshore
    result = _as_wind_solar_frame(frame)
    assert list(result.columns) == ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]
    assert result["wind_offshore_mw"].isna().all()
    assert result.loc[idx[0], "wind_onshore_mw"] == 2.0


# --- gap detection ---


def test_missing_hours_by_day_finds_gaps_and_missing_days():
    present = day_hours("2026-12-01").append(day_hours("2026-12-03"))   # 2 Dec is absent
    series = pd.Series(1.0, index=present)
    series.iloc[-1] = np.nan                                            # last hour of 3 Dec
    result = missing_hours_by_day(series, "2026-12-01", "2026-12-03")
    assert result.to_dict() == {date(2026, 12, 2): 24, date(2026, 12, 3): 1}


def test_missing_hours_use_the_real_length_of_a_dst_day():
    # 25 Oct 2026 has 25 local hours; with 24 present exactly one is missing
    series = pd.Series(1.0, index=day_hours("2026-10-25")[:-1])
    result = missing_hours_by_day(series, "2026-10-25", "2026-10-25")
    assert result.to_dict() == {date(2026, 10, 25): 1}


def test_dataframe_hour_is_missing_if_any_column_is_missing():
    frame = pd.DataFrame({"a": 1.0, "b": 1.0}, index=day_hours("2026-12-01"))
    frame.loc[frame.index[3], "b"] = np.nan
    assert missing_hours_by_day(frame).to_dict() == {date(2026, 12, 1): 1}


# --- quick quality numbers ---


def test_check_prices_counts_gaps_and_duplicates():
    idx = pd.date_range("2026-12-01", periods=4, freq="h", tz="UTC")
    result = check_prices(pd.Series([1.0, 2.0, np.nan, 4.0], index=idx))
    assert result["n_rows"] == 4
    assert result["missing_share"] == 0.25
    assert (result["min"], result["max"]) == (1.0, 4.0)

    duplicated = pd.Series([1.0, 2.0], index=idx[[0, 0]])
    assert check_prices(duplicated)["n_duplicated_index"] == 1