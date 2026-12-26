"""Backtest harness: run models day by day on past data and score them."""

import numpy as np
import pandas as pd

from dayahead import metrics
from dayahead.config import LOCAL_TZ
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


def run_quantile_backtest(
    prices: pd.Series, models: list, start: str, end: str
) -> tuple[pd.Series, dict]:
    """Like run_backtest, for models with `predict_quantiles`.

    Returns the actual prices and a dict {model name: DataFrame of quantile forecasts}. Only hours
    where the actual price and every model's forecast are complete are kept, so all models are
    always compared on exactly the same hours.
    """
    actuals, forecasts = [], {model.name: [] for model in models}
    for date in pd.date_range(start, end, freq="D"):
        day = date.strftime("%Y-%m-%d")
        if date.day == 1:
            print(day, flush=True)
        index = day_hours(day)
        known = prices.iloc[: prices.index.searchsorted(index[0])]
        actuals.append(prices.reindex(index))
        for model in models:
            forecasts[model.name].append(model.predict_quantiles(known, day))

    actual = pd.concat(actuals)
    forecasts = {name: pd.concat(frames) for name, frames in forecasts.items()}
    complete = actual.notna()
    for frame in forecasts.values():
        complete &= frame.notna().all(axis=1)
    return actual[complete], {name: frame[complete] for name, frame in forecasts.items()}


SPIKE_THRESHOLD = 300.0     # EUR/MWh: a day with a price at or above this counts as a spike day


def post_spike_mask(actual: pd.Series, threshold: float = SPIKE_THRESHOLD) -> pd.Series:
    """True for the hours of the days that follow a spike day (the "echo" days)."""
    day = actual.index.tz_convert(LOCAL_TZ).normalize()
    daily_max = actual.groupby(day).max()
    spike_days = daily_max.index[daily_max >= threshold]
    return pd.Series(day.isin(spike_days + pd.DateOffset(days=1)), index=actual.index)


def score_quantiles(actual: pd.Series, forecasts: dict, reference: str = "naive") -> pd.DataFrame:
    """Point metrics of the median (as in `score`) and interval metrics for every model.

    MAE_top5 is the MAE on the 5% most expensive hours and MAE_post_spike the MAE on the days
    after a day with a price of at least SPIKE_THRESHOLD (the "echo" of a spike).

    rMAE is relative to the median of the `reference` model. Interval metrics (average pinball
    loss, coverage and mean width of the 50% and 90% intervals) are filled only for models that
    forecast the quantiles 0.05, 0.25, 0.75 and 0.95.
    """
    y = actual.to_numpy()
    ref = forecasts[reference][0.5].to_numpy()
    top5 = y >= np.quantile(y, 0.95)                    # the 5% most expensive hours
    echo = post_spike_mask(actual).to_numpy()           # hours after a spike day
    table = {}
    for name, quantiles in forecasts.items():
        median = quantiles[0.5].to_numpy()
        row = {
            "MAE": metrics.mae(y, median),
            "RMSE": metrics.rmse(y, median),
            "ME": metrics.me(y, median),
            "rMAE": metrics.rmae(y, median, ref),
            "MAE_top5": metrics.mae(y[top5], median[top5]),
            "MAE_post_spike": metrics.mae(y[echo], median[echo]) if echo.any() else np.nan,
        }
        if {0.05, 0.25, 0.75, 0.95} <= set(quantiles.columns):
            row["pinball"] = metrics.mean_pinball(y, quantiles)
            for level, (low, high) in {"50": (0.25, 0.75), "90": (0.05, 0.95)}.items():
                row[f"cover{level}"] = metrics.coverage(y, quantiles[low], quantiles[high])
                row[f"width{level}"] = metrics.interval_width(quantiles[low], quantiles[high])
        table[name] = row
    return pd.DataFrame(table).T


def forecasts_to_frame(actual: pd.Series, forecasts: dict) -> pd.DataFrame:
    """Flatten backtest results into one table that can be saved as parquet.

    Columns: 'actual' and '<model>__<quantile level>', for example 'lightgbm_q__0.05'.
    """
    frame = actual.rename("actual").to_frame()
    for name, quantiles in forecasts.items():
        for level in quantiles.columns:
            frame[f"{name}__{level}"] = quantiles[level]
    return frame


def frame_to_forecasts(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Inverse of `forecasts_to_frame`: returns the actual prices and {model: quantile table}."""
    levels_by_model: dict = {}
    for column in frame.columns.drop("actual"):
        name, level = column.rsplit("__", 1)
        levels_by_model.setdefault(name, {})[float(level)] = frame[column]
    forecasts = {name: pd.DataFrame(levels) for name, levels in levels_by_model.items()}
    return frame["actual"], forecasts
