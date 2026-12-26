"""Forecasting models.

Model interface: an object with `name` and `predict_quantiles(prices, target_date)`, which returns
a DataFrame with one row per hour of the local day `target_date` (UTC index) and one column per
quantile level (0.5 = median). `prices` is the hourly price history (UTC index) known at issue
time. Every model also has `predict(...)`, the median as a Series.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import Booster, LGBMRegressor

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours, values_days_ago
from dayahead.features import FEATURE_COLUMNS, build_features, make_dataset

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

DEFAULT_LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "deterministic": True,
    "verbose": -1,
}


class LagBenchmark:
    """Forecast = price at the same local hour `lag_days` days before the target day.

    A point forecast: as a quantile forecast it only has the median column.
    """

    def __init__(self, name: str, lag_days: int):
        self.name = name
        self.lag_days = lag_days

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        index = day_hours(target_date)
        values = values_days_ago(prices, index, self.lag_days)
        return pd.Series(values, index=index, name=self.name)

    def predict_quantiles(self, prices: pd.Series, target_date: str) -> pd.DataFrame:
        return self.predict(prices, target_date).to_frame(0.5)


def naive() -> LagBenchmark:
    """Price of the previous day, same hour."""
    return LagBenchmark("naive", 1)


def seasonal_naive() -> LagBenchmark:
    """Price of the same weekday one week earlier, same hour."""
    return LagBenchmark("seasonal_naive", 7)


class HistoricalErrorQuantiles:
    """Probabilistic benchmark: a lag benchmark plus quantiles of its own recent errors.

    For every local hour, the errors (actual - forecast) of the last `window_days` days are
    collected; their quantiles are added to the point forecast. The width of the interval
    depends on the hour but not on the weather or other conditions of the target day.
    """

    def __init__(
        self,
        base: LagBenchmark,
        window_days: int = 90,
        quantiles: tuple = QUANTILES,
        min_errors: int = 30,
    ):
        self.base = base
        self.name = f"{base.name}_q"
        self.window_days = window_days
        self.quantiles = quantiles
        self.min_errors = min_errors

    def predict_quantiles(self, prices: pd.Series, target_date: str) -> pd.DataFrame:
        index = day_hours(target_date)
        point = values_days_ago(prices, index, self.base.lag_days)

        # errors of the base forecast on the days before the target day
        first_day = pd.Timestamp(target_date) - pd.Timedelta(days=self.window_days)
        window = pd.date_range(
            day_hours(first_day.strftime("%Y-%m-%d"))[0], index[0], freq="h", inclusive="left"
        )
        actual = prices.reindex(window).to_numpy()
        errors = pd.Series(
            actual - values_days_ago(prices, window, self.base.lag_days), index=window
        )

        hour = errors.index.tz_convert(LOCAL_TZ).hour
        by_hour = errors.groupby(hour).quantile(list(self.quantiles)).unstack()
        enough = errors.notna().groupby(hour).sum() >= self.min_errors
        by_hour = by_hour.where(enough, np.nan)

        shift = by_hour.reindex(index.tz_convert(LOCAL_TZ).hour).to_numpy()
        return pd.DataFrame(point[:, None] + shift, index=index, columns=list(self.quantiles))

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        return self.predict_quantiles(prices, target_date)[0.5].rename(self.name)


class AsinhTransform:
    """z = asinh((price - a) / b): a variance-stabilising transformation for electricity prices.

    `a` is the median and `b` the median absolute deviation of the training prices. Large positive
    and negative values are compressed, so rare spikes weigh less in the training. The
    transformation is monotone, so a quantile of z maps back to exactly the same quantile of the
    price.
    """

    name = "asinh"

    def __init__(self, a: float = 0.0, b: float = 1.0):
        self.a = a
        self.b = b

    @classmethod
    def fit(cls, prices) -> "AsinhTransform":
        values = np.asarray(prices, dtype=float)
        a = float(np.median(values))
        b = float(np.median(np.abs(values - a)))
        return cls(a, b if b > 0 else 1.0)

    def forward(self, prices):
        return np.arcsinh((np.asarray(prices, dtype=float) - self.a) / self.b)

    def inverse(self, z):
        return self.a + self.b * np.sinh(np.asarray(z, dtype=float))

    def describe(self) -> dict:
        return {"name": self.name, "a": self.a, "b": self.b}


class QuantileLightGBM:
    """One LightGBM model per quantile (pinball loss), with the hour as a feature.

    Needs the day-ahead forecasts (`fundamentals`) next to the prices. Quantiles are sorted so
    they never cross. Hours with a missing input get no forecast (NaN). With
    `target_transform="asinh"` the model is trained on transformed prices and its forecasts are
    converted back, so they are always in EUR/MWh.
    """

    name = "lightgbm_q"

    def __init__(
        self,
        fundamentals: pd.DataFrame,
        quantiles: tuple = QUANTILES,
        params=None,
        target_transform: str | None = None,
        feature_columns: list[str] | None = None,
    ):
        self.fundamentals = fundamentals
        self.quantiles = quantiles
        self.params = {**DEFAULT_LGBM_PARAMS, **(params or {})}
        self.target_transform = target_transform
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.transform = None
        self.models = {}

    def fit(self, prices: pd.Series, start: str, end: str) -> "QuantileLightGBM":
        """Train on all hours of the local days from `start` to `end` (inclusive)."""
        dataset = make_dataset(prices, self.fundamentals, start, end, columns=self.feature_columns)
        return self.fit_table(dataset)

    def fit_table(self, dataset: pd.DataFrame) -> "QuantileLightGBM":
        """Train on an already built table with the feature columns and `price`."""
        features, label = dataset[self.feature_columns], dataset["price"]
        target = label
        if self.target_transform == "asinh":
            self.transform = AsinhTransform.fit(label)
            target = self.transform.forward(label)
        self.models = {
            tau: LGBMRegressor(objective="quantile", alpha=tau, **self.params).fit(features, target)
            for tau in self.quantiles
        }
        return self

    def predict_quantiles(self, prices: pd.Series, target_date: str) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("fit the model before predicting")
        features = build_features(prices, self.fundamentals, target_date)[self.feature_columns]
        raw = np.column_stack([self.models[tau].predict(features) for tau in self.quantiles])
        if self.transform is not None:
            raw = self.transform.inverse(raw)          # back to EUR/MWh
        raw = np.sort(raw, axis=1)
        raw[features.isna().any(axis=1).to_numpy()] = np.nan
        return pd.DataFrame(raw, index=features.index, columns=list(self.quantiles))

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        return self.predict_quantiles(prices, target_date)[0.5].rename(self.name)

    def describe(self) -> dict:
        """Everything that defines this model version, for the experiment log."""
        if self.transform is not None:
            transform = self.transform.describe()
        else:
            transform = {"name": self.target_transform} if self.target_transform else None
        return {
            "model": self.name,
            "quantiles": list(self.quantiles),
            "params": self.params,
            "features": self.feature_columns,
            "target_transform": transform,
        }

    def save(self, directory) -> None:
        """Write one LightGBM file per quantile and a small meta file."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for tau, model in self.models.items():
            booster = getattr(model, "booster_", model)
            booster.save_model(str(directory / f"q{round(tau * 100):02d}.txt"))
        (directory / "meta.json").write_text(json.dumps(self.describe(), indent=2))

    @classmethod
    def load(cls, directory, fundamentals: pd.DataFrame) -> "QuantileLightGBM":
        """Restore a saved model; it gives the same forecasts as the original."""
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        transform = meta.get("target_transform")        # absent in versions saved before v03
        model = cls(
            fundamentals,
            quantiles=tuple(meta["quantiles"]),
            params=meta["params"],
            target_transform=transform["name"] if transform else None,
            feature_columns=meta.get("features"),
        )
        if transform and transform["name"] == "asinh":
            model.transform = AsinhTransform(transform["a"], transform["b"])
        model.models = {
            tau: Booster(model_file=str(directory / f"q{round(tau * 100):02d}.txt"))
            for tau in model.quantiles
        }
        return model


class RollingCalibration:
    """Recalibrates a quantile model on its own recent misses (asymmetric conformalized quantile
    regression).

    For every quantile level the forecast is shifted by that quantile of the model's recent errors
    (actual - forecast), pooled over all hours of the last `window_days` days. If the model was
    too low, its quantile moves up; if too high, down; so each level ends up with its promised
    share of prices below it. Only days from `out_of_sample_from` on are used, because the base
    model must not have seen them in training. With fewer than `min_days` such days the base
    forecast is returned unchanged. A calibrator belongs to one price history: it remembers the
    base forecasts of past days.
    """

    def __init__(
        self,
        base: QuantileLightGBM,
        out_of_sample_from: str,
        window_days: int = 90,
        min_days: int = 30,
    ):
        self.base = base
        self.name = f"{base.name}_cal"
        self.out_of_sample_from = pd.Timestamp(out_of_sample_from)
        self.window_days = window_days
        self.min_days = min_days
        self._cache = {}

    def remember(self, day: str, forecast: pd.DataFrame) -> None:
        """Use a forecast that was stored earlier instead of making it again."""
        self._cache[day] = forecast

    def _base_forecast(self, prices: pd.Series, day: str) -> pd.DataFrame:
        """Forecast of the base model for `day`, made with the prices known before that day."""
        if day not in self._cache:
            known = prices.iloc[: prices.index.searchsorted(day_hours(day)[0])]
            self._cache[day] = self.base.predict_quantiles(known, day)
        return self._cache[day]

    def predict_quantiles(self, prices: pd.Series, target_date: str) -> pd.DataFrame:
        forecast = self._base_forecast(prices, target_date)
        target = pd.Timestamp(target_date)
        first = max(target - pd.Timedelta(days=self.window_days), self.out_of_sample_from)

        misses = []
        for day in pd.date_range(first, target - pd.Timedelta(days=1)).strftime("%Y-%m-%d"):
            base = self._base_forecast(prices, day)
            misses.append(base.rsub(prices.reindex(base.index), axis=0))   # actual - forecast
        if not misses:
            return forecast
        misses = pd.concat(misses).dropna()
        if misses.index.tz_convert(LOCAL_TZ).normalize().nunique() < self.min_days:
            return forecast

        shifts = np.array([misses[tau].quantile(tau) for tau in forecast.columns])
        adjusted = np.sort(forecast.to_numpy() + shifts, axis=1)     # keep quantiles in order
        return pd.DataFrame(adjusted, index=forecast.index, columns=forecast.columns)

    def predict(self, prices: pd.Series, target_date: str) -> pd.Series:
        return self.predict_quantiles(prices, target_date)[0.5].rename(self.name)

    def describe(self) -> dict:
        return {
            "model": self.name,
            "base": self.base.describe(),
            "out_of_sample_from": str(self.out_of_sample_from.date()),
            "window_days": self.window_days,
            "min_days": self.min_days,
        }

    def save(self, directory) -> None:
        """Save the base model and the calibration settings."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.base.save(directory / "base")
        (directory / "meta.json").write_text(json.dumps(self.describe(), indent=2))

    @classmethod
    def load(cls, directory, fundamentals: pd.DataFrame) -> "RollingCalibration":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        base = QuantileLightGBM.load(directory / "base", fundamentals)
        return cls(
            base,
            out_of_sample_from=meta["out_of_sample_from"],
            window_days=meta["window_days"],
            min_days=meta["min_days"],
        )
