"""Forecasting models. Benchmarks for now; quantile models are added later.

Model interface: an object with `name` and `predict(prices, target_date) -> pd.Series`.
`prices` is the hourly price history (UTC index) known at issue time. The result is the
forecast for every hour of the local day `target_date`, indexed in UTC.
"""

import pandas as pd

from dayahead.data import day_hours, values_days_ago


class LagBenchmark:
    """Forecast = price at the same local hour `lag_days` days before the target day."""

    def __init__(self, name: str, lag_days: int):
        self.name = name
        self.lag_days = lag_days

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        index = day_hours(target_date)
        values = values_days_ago(prices, index, self.lag_days)
        return pd.Series(values, index=index, name=self.name)


def naive() -> LagBenchmark:
    """Price of the previous day, same hour."""
    return LagBenchmark("naive", 1)


def seasonal_naive() -> LagBenchmark:
    """Price of the same weekday one week earlier, same hour."""
    return LagBenchmark("seasonal_naive", 7)
