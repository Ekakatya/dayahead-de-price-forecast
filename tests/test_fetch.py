"""ENTSO-E loading logic (data.py), tested with a fake client: no network, no token.

- the extra boundary interval is cut off (96 rows, not 97) and the index is converted to UTC
- load, wind and solar forecasts come back with our column names
- transient errors are retried (up to 4 attempts); "no data" is not retried
"""

import numpy as np
import pandas as pd
import pytest
from entsoe.exceptions import NoMatchingDataError
from tenacity import wait_none

import dayahead.data as data
from dayahead.data import fetch_day_ahead_prices, fetch_load_forecast, fetch_wind_solar_forecast


class FakeClient:
    """Answers (or raises) the given items one by one, whichever query method is called."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def _next(self, *args, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    query_day_ahead_prices = _next
    query_load_forecast = _next
    query_wind_and_solar_forecast = _next


@pytest.fixture
def no_wait(monkeypatch):
    """Do not really sleep between retries."""
    for fetch in (fetch_day_ahead_prices, fetch_load_forecast, fetch_wind_solar_forecast):
        monkeypatch.setattr(fetch.retry, "wait", wait_none())


def install(monkeypatch, answers) -> FakeClient:
    fake = FakeClient(answers)
    monkeypatch.setattr(data, "_client", lambda: fake)
    return fake


def one_day_plus_boundary() -> pd.DatetimeIndex:
    """What entsoe-py gives for one day: 96 quarter-hours + the first one of the next day."""
    return pd.date_range("2026-12-02", periods=97, freq="15min", tz="Europe/Brussels")


def test_prices_are_cut_to_the_requested_days_and_converted_to_utc(monkeypatch):
    answer = pd.Series(np.arange(97.0), index=one_day_plus_boundary())
    install(monkeypatch, [answer])

    result = fetch_day_ahead_prices("2026-12-02", "2026-12-03")

    assert len(result) == 96                       # the extra boundary interval is gone
    assert result.name == "price_eur_mwh"
    assert str(result.index.tz) == "UTC"
    assert result.index[0] == pd.Timestamp("2026-12-02", tz="Europe/Berlin")
    assert result.iloc[0] == 0.0 and result.iloc[-1] == 95.0


def test_load_forecast_is_loaded_as_a_series(monkeypatch):
    answer = pd.DataFrame({"Forecasted Load": np.arange(97.0)}, index=one_day_plus_boundary())
    install(monkeypatch, [answer])

    result = fetch_load_forecast("2026-12-02", "2026-12-03")

    assert len(result) == 96
    assert result.name == "load_forecast_mw"


def test_wind_solar_forecast_gets_our_column_names(monkeypatch):
    columns = ["Solar", "Wind Offshore", "Wind Onshore"]
    answer = pd.DataFrame(1.0, index=one_day_plus_boundary(), columns=columns)
    install(monkeypatch, [answer])

    result = fetch_wind_solar_forecast("2026-12-02", "2026-12-03")

    assert len(result) == 96
    assert set(result.columns) == {"solar_mw", "wind_onshore_mw", "wind_offshore_mw"}


def test_transient_errors_are_retried(monkeypatch, no_wait):
    answer = pd.Series(np.arange(97.0), index=one_day_plus_boundary())
    fake = install(monkeypatch, [ConnectionError("boom"), ConnectionError("boom"), answer])

    result = fetch_day_ahead_prices("2026-12-02", "2026-12-03")

    assert len(result) == 96
    assert fake.calls == 3


def test_gives_up_after_four_attempts(monkeypatch, no_wait):
    fake = install(monkeypatch, [ConnectionError("boom")] * 5)

    with pytest.raises(ConnectionError):
        fetch_day_ahead_prices("2026-12-02", "2026-12-03")

    assert fake.calls == 4


def test_no_data_is_not_retried(monkeypatch, no_wait):
    fake = install(monkeypatch, [NoMatchingDataError()])

    with pytest.raises(NoMatchingDataError):
        fetch_day_ahead_prices("2026-12-02", "2026-12-03")

    assert fake.calls == 1
