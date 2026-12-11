"""Benchmark models (models.py).

- naive = same local hour yesterday; seasonal naive = same local hour a week ago
- lags follow local clock time, not a plain 24-hour shift, across DST changes
- forecasts are complete (23 / 24 / 25 values, no gaps) on and after DST change days
"""

import numpy as np
import pandas as pd
import pytest

from dayahead.config import LOCAL_TZ
from dayahead.models import naive, seasonal_naive


def make_prices(start: str, end: str) -> pd.Series:
    """Hourly UTC series with distinct, deterministic values."""
    idx = pd.date_range(start, end, freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    return pd.Series(np.arange(len(idx), dtype=float), index=idx)


def local(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts, tz=LOCAL_TZ)


def test_naive_uses_previous_day_same_hour():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    fc = naive().predict(prices, "2026-12-10")
    assert len(fc) == 24
    assert fc[local("2026-12-10 10:00")] == prices[local("2026-12-09 10:00")]


def test_seasonal_naive_uses_same_weekday_last_week():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    fc = seasonal_naive().predict(prices, "2026-12-10")
    assert fc[local("2026-12-10 10:00")] == prices[local("2026-12-03 10:00")]


@pytest.mark.parametrize("model", [naive(), seasonal_naive()])
@pytest.mark.parametrize(
    "day, n_hours",
    [
        ("2026-03-29", 23),   # spring change: 23-hour day
        ("2026-03-30", 24),   # day after: source day had the skipped hour
        ("2026-10-25", 25),   # autumn change: 25-hour day
        ("2026-10-26", 24),   # day after: source day had the repeated hour
    ],
)
def test_forecast_is_complete_around_dst(model, day, n_hours):
    prices = make_prices("2026-03-01", "2026-11-15 23:00")
    fc = model.predict(prices, day)
    assert len(fc) == n_hours
    assert not fc.isna().any()


def test_lag_follows_local_clock_not_24_hours():
    # target 2026-10-26 00:00 local; the previous day is the 25-hour day.
    # Same clock time yesterday = 2026-10-25 00:00 local (a plain 24 h shift would give 01:00).
    prices = make_prices("2026-10-01", "2026-11-15 23:00")
    fc = naive().predict(prices, "2026-10-26")
    assert fc[local("2026-10-26 00:00")] == prices[local("2026-10-25 00:00")]
