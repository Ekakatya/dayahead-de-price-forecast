"""Features for the day-ahead price model: one row per hour of the target day T.

The forecast is issued on day D = T - 1 before the auction closes, so only information known
then may be used: prices up to the end of D, day-ahead forecasts of load / solar / wind for T
(and for earlier days), and the calendar. One function is used for the backtest and for the live
run, so the leakage rules are enforced in a single place.
"""

from functools import cache

import holidays
import numpy as np
import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours, values_days_ago

PRICE_LAGS = (1, 2, 3, 7)      # same local hour, this many days before the target day
MEAN_WINDOW_DAYS = 7           # same-hour mean over the last 7 days

FEATURE_COLUMNS = [
    # price history
    "price_lag_1d",
    "price_lag_2d",
    "price_lag_3d",
    "price_lag_7d",
    "price_mean_1d",
    "price_min_1d",
    "price_max_1d",
    "price_same_hour_mean_7d",
    # day-ahead fundamentals for the target day
    "load_forecast_mw",
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "wind_total_mw",
    "residual_load_mw",
    "residual_load_change_1d",
    "residual_load_change_7d",
    "residual_load_ramp_1h",
    # calendar
    "hour",
    "day_of_week",
    "month",
    "is_public_holiday",
    "is_dst_day",
]


@cache
def _german_holidays(year: int) -> frozenset:
    """Public holidays valid in all of Germany (regional holidays are ignored)."""
    return frozenset(holidays.Germany(years=year))


def build_features(
    prices: pd.Series, fundamentals: pd.DataFrame, target_date: str
) -> pd.DataFrame:
    """Features for every hour of the local day `target_date`; index = UTC hours of that day.

    prices: hourly price history (UTC index). fundamentals: hourly day-ahead forecasts (UTC index)
    with columns load_forecast_mw, solar_mw, wind_onshore_mw, wind_offshore_mw.

    Prices are cut off at the start of the target day and fundamentals at its end, so even if the
    caller passes more data, nothing from the future can enter. A feature whose inputs are
    missing is NaN (never guessed).
    """
    index = day_hours(target_date)
    prices = prices.iloc[: prices.index.searchsorted(index[0])]
    fundamentals = fundamentals.iloc[: fundamentals.index.searchsorted(index[-1], side="right")]

    features = pd.DataFrame(index=index)

    # --- price history: same local hour on earlier days ---
    lags = {d: values_days_ago(prices, index, d) for d in range(1, MEAN_WINDOW_DAYS + 1)}
    for d in PRICE_LAGS:
        features[f"price_lag_{d}d"] = lags[d]
    features["price_same_hour_mean_7d"] = np.mean(list(lags.values()), axis=0)

    # --- price history: statistics of the previous day D (all 24 hours must be present) ---
    previous_day = (pd.Timestamp(target_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    yesterday = prices.reindex(day_hours(previous_day))
    features["price_mean_1d"] = yesterday.mean(skipna=False)
    features["price_min_1d"] = yesterday.min(skipna=False)
    features["price_max_1d"] = yesterday.max(skipna=False)

    # --- day-ahead fundamentals for the target day ---
    forecast = fundamentals.reindex(index)
    features["load_forecast_mw"] = forecast["load_forecast_mw"]
    features["solar_mw"] = forecast["solar_mw"]
    features["wind_onshore_mw"] = forecast["wind_onshore_mw"]
    features["wind_offshore_mw"] = forecast["wind_offshore_mw"]
    features["wind_total_mw"] = forecast["wind_onshore_mw"] + forecast["wind_offshore_mw"]

    residual_all = (
        fundamentals["load_forecast_mw"]
        - fundamentals["solar_mw"]
        - fundamentals["wind_onshore_mw"]
        - fundamentals["wind_offshore_mw"]
    )
    residual = residual_all.reindex(index)
    features["residual_load_mw"] = residual
    for d in (1, 7):
        features[f"residual_load_change_{d}d"] = residual - values_days_ago(residual_all, index, d)
    previous_hour = residual_all.reindex(index - pd.Timedelta(hours=1)).to_numpy()
    features["residual_load_ramp_1h"] = residual - previous_hour

    # --- calendar ---
    local = index.tz_convert(LOCAL_TZ)
    day = pd.Timestamp(target_date).date()
    features["hour"] = local.hour
    features["day_of_week"] = local.dayofweek
    features["month"] = local.month
    features["is_public_holiday"] = int(day in _german_holidays(day.year))
    features["is_dst_day"] = int(len(index) != 24)

    return features[FEATURE_COLUMNS]


def make_dataset(
    prices: pd.Series, fundamentals: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """Training table: one row per hour for every local day from `start` to `end` (inclusive).

    Columns: FEATURE_COLUMNS + `price` (the label, the real price of that hour).
    Hours where any feature or the label is missing are dropped.
    """
    frames = []
    for date in pd.date_range(start, end, freq="D"):
        frame = build_features(prices, fundamentals, date.strftime("%Y-%m-%d"))
        frame["price"] = prices.reindex(frame.index)
        frames.append(frame)
    return pd.concat(frames).dropna()