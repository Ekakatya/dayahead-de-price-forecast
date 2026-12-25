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

MIN_WINDOW_SHARE = 0.5         # a window median needs at least half of its hours (or days)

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


# Robust price history (from v04): medians ignore a single spike day, so the model can tell a
# one-day spike from a lasting high-price period. Not part of the base set of v01-v03.
ROBUST_FEATURE_COLUMNS = [
    "price_median_7d",             # median of all hours of the last 7 days
    "price_median_30d",            # median of all hours of the last 30 days
    "price_same_hour_median_7d",   # median of this hour over the last 7 days
    "price_excess_1d",             # mean of yesterday minus the 7-day median
]
ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + ROBUST_FEATURE_COLUMNS

# Fuel and carbon prices (from v05). They are present only if the fundamentals were passed through
# sources.add_fuel_features, which enforces their cut-off.
FUEL_FEATURE_COLUMNS = ["ttf_last", "ttf_change_5d", "co2_last"]


@cache
def _german_holidays(year: int) -> frozenset:
    """Public holidays valid in all of Germany (regional holidays are ignored)."""
    return frozenset(holidays.Germany(years=year))


def _window_median(prices: pd.Series, target_date: str, days: int) -> float:
    """Median of all hourly prices of the `days` local days before the target day.

    NaN if less than half of the hours of the window are known (never a guess from few values).
    """
    first_day = pd.Timestamp(target_date) - pd.Timedelta(days=days)
    window = pd.date_range(
        day_hours(first_day.strftime("%Y-%m-%d"))[0],
        day_hours(target_date)[0],
        freq="h",
        inclusive="left",
    )
    values = prices.reindex(window).dropna()
    if len(values) < MIN_WINDOW_SHARE * len(window):
        return np.nan
    return float(values.median())


def build_features(
    prices: pd.Series, fundamentals: pd.DataFrame, target_date: str
) -> pd.DataFrame:
    """Features for every hour of the local day `target_date`; index = UTC hours of that day.

    Returns all columns (ALL_FEATURE_COLUMNS); a model uses the columns it was trained on.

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

    # --- price history: robust medians (tolerate a few missing hours) ---
    features["price_median_7d"] = _window_median(prices, target_date, 7)
    features["price_median_30d"] = _window_median(prices, target_date, 30)
    same_hour = pd.DataFrame(lags)
    enough = same_hour.notna().sum(axis=1) >= MIN_WINDOW_SHARE * MEAN_WINDOW_DAYS
    features["price_same_hour_median_7d"] = same_hour.median(axis=1).where(enough).to_numpy()
    features["price_excess_1d"] = features["price_mean_1d"] - features["price_median_7d"]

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
    features["day_of_week"] = local.day_of_week
    features["month"] = local.month
    features["is_public_holiday"] = int(day in _german_holidays(day.year))
    features["is_dst_day"] = int(len(index) != 24)

    extra = [c for c in FUEL_FEATURE_COLUMNS if c in forecast]
    for column in extra:
        features[column] = forecast[column]

    return features[ALL_FEATURE_COLUMNS + extra]


def make_dataset(
    prices: pd.Series,
    fundamentals: pd.DataFrame,
    start: str,
    end: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Training table: one row per hour for every local day from `start` to `end` (inclusive).

    Columns: `columns` (default FEATURE_COLUMNS, the base set) + `price` (the label, the real
    price of that hour). Hours where any of these features or the label is missing are dropped;
    other features do not matter, so a model is never affected by features it does not use.
    """
    columns = list(columns or FEATURE_COLUMNS)
    frames = []
    for date in pd.date_range(start, end, freq="D"):
        frame = build_features(prices, fundamentals, date.strftime("%Y-%m-%d"))[columns].copy()
        frame["price"] = prices.reindex(frame.index)
        frames.append(frame)
    return pd.concat(frames).dropna()