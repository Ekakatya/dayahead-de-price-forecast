"""Backtest harness: run models day by day on past data and score them."""

import pandas as pd

from dayahead import metrics
from dayahead.data import day_hours


def run_backtest(prices: pd.Series, models: list, start: str, end: str) -> pd.DataFrame:
    """Forecast every local day from `start` to `end` (inclusive) with every model.

    For each target day a model only sees prices BEFORE that day starts, which is what
    is known when the forecast is issued (the day before, ahead of the auction).
    Returns one row per hour with columns: actual + one column per model.
    Hours where the actual or ANY model forecast is missing are dropped, so all models
    are always compared on exactly the same hours.
    """
    frames = []
    for date in pd.date_range(start, end, freq="D"):
        day = date.strftime("%Y-%m-%d")
        index = day_hours(day)
        known = prices.iloc[: prices.index.searchsorted(index[0])]
        frame = pd.DataFrame({"actual": prices.reindex(index)})
        for model in models:
            frame[model.name] = model.predict(known, day)
        frames.append(frame)
    return pd.concat(frames).dropna()


def score(results: pd.DataFrame, reference: str = "naive") -> pd.DataFrame:
    """MAE, RMSE, ME and rMAE (relative to `reference`) per model."""
    y = results["actual"].to_numpy()
    ref = results[reference].to_numpy()
    table = {}
    for name in results.columns.drop("actual"):
        f = results[name].to_numpy()
        table[name] = {
            "MAE": metrics.mae(y, f),
            "RMSE": metrics.rmse(y, f),
            "ME": metrics.me(y, f),
            "rMAE": metrics.rmae(y, f, ref),
        }
    return pd.DataFrame(table).T
