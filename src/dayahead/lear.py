"""LEAR benchmark: one LASSO regression per hour of the day (Lago et al., 2021).

Inputs for target day d: all 24 prices of d-1, d-2, d-3 and d-7, the load and the renewables
(wind + solar) forecasts of d, d-1 and d-7, and the weekday. The model is fitted again for every
day on the last `calibration_days` days. Quantiles come from its own errors of the last
`error_days` days, hour by hour.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.models import QUANTILES, AsinhTransform

PRICE_LAGS = (1, 2, 3, 7)
FORECAST_LAGS = (0, 1, 7)


def by_day(series: pd.Series) -> pd.DataFrame:
    """Hourly UTC series -> one row per local day, one column per local hour 0..23.

    The repeated autumn hour is averaged; the skipped spring hour takes the hour before it.
    """
    local = series.index.tz_convert(LOCAL_TZ)
    table = series.groupby([local.tz_localize(None).normalize(), local.hour]).mean().unstack()
    table = table.reindex(columns=range(24))
    spring = [d for d in table.index if len(day_hours(f"{d:%Y-%m-%d}")) == 23]
    table.loc[spring] = table.loc[spring].ffill(axis=1)
    return table


def _scale(values: np.ndarray) -> AsinhTransform:
    return AsinhTransform.fit(values[~np.isnan(values)])


class LEAR:
    name = "lear_q"

    def __init__(self, fundamentals: pd.DataFrame, calibration_days: int = 728,
                 error_days: int = 90, min_errors: int = 30, quantiles: tuple = QUANTILES,
                 use_renewables: bool = True):
        self.exogenous = [by_day(fundamentals["load_forecast_mw"])]
        if use_renewables:
            renewables = fundamentals[["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]]
            self.exogenous.append(by_day(renewables.sum(axis=1, min_count=3)))
        self.calibration_days = calibration_days
        self.error_days = error_days
        self.min_errors = min_errors
        self.quantiles = quantiles
        self.cache = {}       # target day -> 24 point forecasts

    def _inputs(self, prices: pd.DataFrame, days: pd.DatetimeIndex):
        """(scaled inputs, price transform) for the days; the last one is the target day."""
        price_scale = _scale(prices.reindex(days[:-1]).to_numpy())
        blocks = []
        for lag in PRICE_LAGS:
            values = prices.reindex(days - pd.Timedelta(days=lag)).to_numpy()
            blocks.append(price_scale.forward(values))
        for table in self.exogenous:
            scale = _scale(table.reindex(days[:-1]).to_numpy())
            for lag in FORECAST_LAGS:
                values = table.reindex(days - pd.Timedelta(days=lag)).to_numpy()
                blocks.append(scale.forward(values))
        blocks.append(np.eye(7)[days.day_of_week])
        return np.hstack(blocks), price_scale

    def point(self, prices: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
        """24 forecasts for `day` from prices (day x hour table) before it."""
        if day in self.cache:
            return self.cache[day]
        prices = prices[prices.index < day]
        days = pd.date_range(end=day, periods=self.calibration_days + 1, freq="D")
        inputs, scale = self._inputs(prices, days)
        history, target = inputs[:-1], inputs[-1:]
        labels = scale.forward(prices.reindex(days[:-1]).to_numpy())
        complete = ~np.isnan(history).any(axis=1) & ~np.isnan(labels).any(axis=1)
        forecast = np.full(24, np.nan)
        # LassoLarsIC needs more days than inputs
        if complete.sum() > history.shape[1] + 30 and not np.isnan(target).any():
            for hour in range(24):
                model = LassoLarsIC(criterion="aic", max_iter=2500)
                model.fit(history[complete], labels[complete, hour])
                forecast[hour] = model.predict(target)[0]
            forecast = scale.inverse(forecast)
        self.cache[day] = forecast
        return forecast

    def predict_quantiles(self, prices: pd.Series, target_date: str) -> pd.DataFrame:
        index = day_hours(target_date)
        table = by_day(prices.iloc[: prices.index.searchsorted(index[0])])
        day = pd.Timestamp(target_date)
        past = pd.date_range(end=day - pd.Timedelta(days=1), periods=self.error_days, freq="D")
        errors = table.reindex(past).to_numpy() - np.array([self.point(table, d) for d in past])

        shifts = np.full((24, len(self.quantiles)), np.nan)
        for hour in range(24):
            known = errors[:, hour][~np.isnan(errors[:, hour])]
            if len(known) >= self.min_errors:
                shifts[hour] = np.quantile(known, self.quantiles)

        hours = index.tz_convert(LOCAL_TZ).hour
        values = self.point(table, day)[hours][:, None] + shifts[hours]
        return pd.DataFrame(values, index=index, columns=list(self.quantiles))

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        return self.predict_quantiles(prices, target_date)[0.5].rename(self.name)


class LearWithOwnForecast(LEAR):
    """LEAR learns from the published forecasts; only the delivery day gets our own wind and
    solar forecast (own_fundamentals)."""

    def __init__(self, fundamentals: pd.DataFrame, own_fundamentals: pd.DataFrame, **settings):
        super().__init__(fundamentals, **settings)
        self.own = LEAR(own_fundamentals).exogenous[1]

    def _inputs(self, prices: pd.DataFrame, days: pd.DatetimeIndex):
        inputs, price_scale = super()._inputs(prices, days)
        published = self.exogenous[1].reindex(days[:-1]).to_numpy()
        target = self.own.reindex(days[-1:]).to_numpy()
        # columns 168-191: renewables of day d, after 4x24 prices and 3x24 load
        inputs[-1, 168:192] = _scale(published).forward(target)[0]
        return inputs, price_scale
