"""Forecasting models. Benchmarks for now; quantile models are added later.

Model interface: an object with `name` and `predict(prices, target_date) -> pd.Series`.
`prices` is the hourly price history (UTC index) known at issue time. The result is the
forecast for every hour of the local day `target_date`, indexed in UTC.
"""

import numpy as np
import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours


def prices_days_ago(prices: pd.Series, index: pd.DatetimeIndex, days: int) -> np.ndarray:
    """Price at the same LOCAL clock time `days` days earlier, for each timestamp in `index`.

    Shifting by local calendar days (not by 24 h) keeps hours aligned across DST changes.
    Repeated autumn hour -> its first occurrence; skipped spring hour -> the next hour.
    """
    wall = index.tz_convert(LOCAL_TZ).tz_localize(None) - pd.Timedelta(days=days)
    source = wall.tz_localize(
        LOCAL_TZ,
        ambiguous=np.ones(len(wall), dtype=bool),
        nonexistent="shift_forward",
    )
    return prices.reindex(source.tz_convert("UTC")).to_numpy()


class LagBenchmark:
    """Forecast = price at the same local hour `lag_days` days before the target day."""

    def __init__(self, name: str, lag_days: int):
        self.name = name
        self.lag_days = lag_days

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        index = day_hours(target_date)
        values = prices_days_ago(prices, index, self.lag_days)
        return pd.Series(values, index=index, name=self.name)


def naive() -> LagBenchmark:
    """Price of the previous day, same hour."""
    return LagBenchmark("naive", 1)


def seasonal_naive() -> LagBenchmark:
    """Price of the same weekday one week earlier, same hour."""
    return LagBenchmark("seasonal_naive", 7)
