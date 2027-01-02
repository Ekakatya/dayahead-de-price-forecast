"""Daily forecasts of all live models, stored in a journal and scored when prices are known.

Issue day D, delivery day T = D + 1. A forecast counts as "on time" if it was made before 12:00
German time on D. Wind and solar forecasts for T are usually published later, so there are two
groups: models without them (they can be on time) and models with them (marked late).

The LightGBM models are retrained every week on everything up to the last Sunday before D. LEAR is
refitted every day, as usual for it. Past days needed for the calibration are filled in once with
the model that would have existed then ("backfill"); they are never counted in the scores.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.features import ALL_FEATURE_COLUMNS, FUEL_FEATURE_COLUMNS, build_features
from dayahead.lear import LEAR, LearWithOwnForecast, by_day
from dayahead.models import (
    QUANTILES,
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
)

NO_WIND_COLUMNS = [
    c for c in ALL_FEATURE_COLUMNS + FUEL_FEATURE_COLUMNS
    if not any(word in c for word in ("wind", "solar", "residual"))
]
LGBM_FEATURES = {
    "lgbm_nw": NO_WIND_COLUMNS,
    "lgbm_v04": ALL_FEATURE_COLUMNS,
    "lgbm_v05": ALL_FEATURE_COLUMNS + FUEL_FEATURE_COLUMNS,
}
MORNING = ("naive_q", "lear_nw", "lgbm_nw")       # do not need wind and solar of T
FULL = ("lear", "lgbm_v04", "lgbm_v05")
# shadow models: own wind and solar forecast from weather, recorded but not issued yet
OWN = ("lear_own", "lgbm_own")
MODELS = MORNING + FULL + OWN
WIND_COLUMNS = ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]

Q_COLUMNS = [f"q{round(t * 100):02d}" for t in QUANTILES]
RAW_COLUMNS = [f"raw{round(t * 100):02d}" for t in QUANTILES]
KEY_COLUMNS = ["delivery_day", "hour_utc", "model", "kind", "issued_at_utc", "on_time"]


@dataclass
class Settings:
    train_start: str = "2019-01-08"
    calibration_days: int = 90
    min_calibration_days: int = 30
    lear_days: int = 728
    lgbm_params: dict = field(default_factory=dict)


def train_cutoff(delivery: str) -> str:
    """The last Sunday before the issue day: the model changes once a week, on Monday."""
    issue = pd.Timestamp(delivery) - pd.Timedelta(days=1)
    return f"{issue - pd.Timedelta(days=issue.weekday() + 1):%Y-%m-%d}"


def on_time(delivery: str, issued: pd.Timestamp) -> bool:
    auction = pd.Timestamp(delivery) - pd.Timedelta(days=1) + pd.Timedelta(hours=12)
    return issued < auction.tz_localize(LOCAL_TZ)


def read_journal(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=KEY_COLUMNS + Q_COLUMNS + RAW_COLUMNS)
    journal = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    journal["hour_utc"] = pd.to_datetime(journal["hour_utc"], utc=True)
    return journal


def write_journal(journal: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    journal = journal.sort_values(["delivery_day", "model", "hour_utc"])
    for month, rows in journal.groupby(journal["delivery_day"].str[:7]):
        rows.to_csv(folder / f"{month}.csv", index=False, float_format="%.3f")


class Live:
    def __init__(self, prices: pd.Series, fundamentals: pd.DataFrame, models_dir: Path,
                 journal_dir: Path, settings: Settings | None = None,
                 own_wind: pd.DataFrame | None = None):
        """fundamentals: hourly forecasts including the fuel columns.

        own_wind: our forecast of wind and solar from weather, for the shadow models.
        """
        self.own = None
        if own_wind is not None:
            hours = fundamentals.index.union(own_wind.dropna().index)
            self.own = fundamentals.reindex(hours)
            self.own.loc[own_wind.dropna().index, WIND_COLUMNS] = own_wind.dropna()[WIND_COLUMNS]
        self.prices = prices
        self.fundamentals = fundamentals
        self.models_dir = models_dir
        self.journal_dir = journal_dir
        self.settings = settings or Settings()
        self.journal = read_journal(journal_dir)
        self._table = None
        self._models = {}

    def _known(self, delivery: str) -> pd.Series:
        return self.prices.iloc[: self.prices.index.searchsorted(day_hours(delivery)[0])]

    def lgbm(self, name: str, cutoff: str) -> QuantileLightGBM:
        """The model of the week: loaded if it was saved, otherwise trained."""
        if name == "lgbm_own" and (name, cutoff) not in self._models:
            # the v05 model of the week, fed with our own wind and solar
            self.lgbm("lgbm_v05", cutoff)
            self._models[name, cutoff] = QuantileLightGBM.load(
                self.models_dir / "lgbm_v05" / cutoff, self.own)
        if (name, cutoff) in self._models:
            return self._models[name, cutoff]
        folder = self.models_dir / name / cutoff
        if (folder / "meta.json").exists():
            model = QuantileLightGBM.load(folder, self.fundamentals)
        else:
            if self._table is None:      # built once; each row uses only what was known then
                print("  building the training table ...", flush=True)
                columns = ALL_FEATURE_COLUMNS + FUEL_FEATURE_COLUMNS
                last = self.prices.index.max().tz_convert(LOCAL_TZ)
                parts = []
                for day in pd.date_range(self.settings.train_start, f"{last:%Y-%m-%d}"):
                    d = f"{day:%Y-%m-%d}"
                    part = make_dataset_day(self.prices, self.fundamentals, d, columns)
                    parts.append(part)
                self._table = pd.concat(parts)
            print(f"  training {name} on data up to {cutoff}", flush=True)
            columns = LGBM_FEATURES[name]
            end = day_hours(cutoff)[-1]
            rows = self._table.loc[:end, [*columns, "price"]].dropna()
            if rows.empty:
                raise ValueError("no training rows: is an input (for example fuels) missing?")
            model = QuantileLightGBM(
                self.fundamentals, target_transform="asinh", feature_columns=columns,
                params=self.settings.lgbm_params,
            ).fit_table(rows)
            model.save(folder)
        self._models[name, cutoff] = model
        return model

    def _lear(self, name: str) -> LEAR:
        if name not in self._models:
            settings = {
                "calibration_days": self.settings.lear_days,
                "error_days": self.settings.calibration_days,
                "min_errors": self.settings.min_calibration_days,
            }
            if name == "lear_own":
                model = LearWithOwnForecast(self.fundamentals, self.own, **settings)
                model.name = name
            else:
                model = LEAR(self.fundamentals, use_renewables=name == "lear", **settings)
            stored = self.journal[self.journal["model"] == name]
            if len(stored):
                table = by_day(stored.set_index("hour_utc")["raw50"].sort_index())
                model.cache = {day: row.to_numpy() for day, row in table.iterrows()}
            self._models[name] = model
        return self._models[name]

    def raw_forecast(self, name: str, delivery: str) -> pd.DataFrame:
        """Forecast before calibration (columns = quantiles; LEAR has only the median)."""
        known = self._known(delivery)
        index = day_hours(delivery)
        if name == "naive_q":
            return HistoricalErrorQuantiles(naive()).predict_quantiles(known, delivery)
        if name.startswith("lear"):
            values = self._lear(name).point(by_day(known), pd.Timestamp(delivery))
            frame = pd.DataFrame(np.nan, index=index, columns=list(QUANTILES))
            frame[0.5] = values[index.tz_convert(LOCAL_TZ).hour]
            return frame
        return self.lgbm(name, train_cutoff(delivery)).predict_quantiles(known, delivery)

    def calibrated(self, name: str, delivery: str, raw: pd.DataFrame) -> pd.DataFrame:
        if name == "naive_q":
            return raw
        known = self._known(delivery)
        if name.startswith("lear"):
            return self._lear(name).predict_quantiles(known, delivery)
        stored = self.journal[self.journal["model"] == name]
        first = stored["delivery_day"].min() if len(stored) else delivery
        wrapper = RollingCalibration(
            self.lgbm(name, train_cutoff(delivery)), out_of_sample_from=first,
            window_days=self.settings.calibration_days,
            min_days=self.settings.min_calibration_days,
        )
        for day, rows in stored.groupby("delivery_day"):
            frame = rows.set_index("hour_utc")[RAW_COLUMNS]
            frame.columns = list(QUANTILES)
            wrapper.remember(day, frame)
        start = pd.Timestamp(delivery) - pd.Timedelta(days=self.settings.calibration_days)
        for day in pd.date_range(max(start, pd.Timestamp(first)),
                                 pd.Timestamp(delivery) - pd.Timedelta(days=1)):
            if f"{day:%Y-%m-%d}" not in set(stored["delivery_day"]):
                wrapper.remember(f"{day:%Y-%m-%d}", raw.iloc[0:0])   # no forecast that day
        wrapper.remember(delivery, raw)
        return wrapper.predict_quantiles(known, delivery)

    def _append(self, name, delivery, kind, issued, forecast, raw) -> None:
        rows = pd.DataFrame(
            {"delivery_day": delivery, "hour_utc": raw.index, "model": name, "kind": kind,
             "issued_at_utc": f"{issued:%Y-%m-%d %H:%M}", "on_time": on_time(delivery, issued)}
        )
        rows[Q_COLUMNS] = forecast.to_numpy()
        rows[RAW_COLUMNS] = raw.to_numpy()
        self.journal = rows if self.journal.empty else pd.concat(
            [self.journal, rows], ignore_index=True
        )

    def backfill(self, name: str, delivery: str, issued: pd.Timestamp) -> None:
        """Raw forecasts for the past days of the calibration window that are not stored yet."""
        have = set(self.journal.loc[self.journal["model"] == name, "delivery_day"])
        end = pd.Timestamp(delivery) - pd.Timedelta(days=1)
        days = pd.date_range(end=end, periods=self.settings.calibration_days, freq="D")
        missing = [f"{d:%Y-%m-%d}" for d in days if f"{d:%Y-%m-%d}" not in have]
        for number, day in enumerate(missing):
            if number % 10 == 0 and len(missing) > 1:
                print(f"  {name}: backfill {number}/{len(missing)}", flush=True)
            raw = self.raw_forecast(name, day)
            if raw[0.5].notna().all():
                self._append(name, day, "backfill", issued, raw, raw)
        self._models.pop(name, None)      # LEAR keeps its cache in the journal

    def _forecast_one(self, name: str, delivery: str, issued: pd.Timestamp, clock) -> str:
        if name != "naive_q":
            self.backfill(name, delivery, issued)
        raw = self.raw_forecast(name, delivery)
        if not raw[0.5].notna().all():
            return "skipped: inputs missing"
        forecast = self.calibrated(name, delivery, raw)
        stamp = clock() if clock else issued
        self._append(name, delivery, "live", stamp, forecast, raw)
        write_journal(self.journal, self.journal_dir)     # a later failure loses nothing
        return "stored" + ("" if on_time(delivery, stamp) else " (late)")

    def forecast(self, delivery: str, issued: pd.Timestamp, clock=None) -> dict:
        """Add the forecasts for `delivery` that are possible now. The first one is kept.

        clock: returns the current time; a long run is then stamped when each forecast is
        stored, not when it started.
        """
        status = {}
        for name in MODELS:
            done = self.journal[
                (self.journal["model"] == name) & (self.journal["delivery_day"] == delivery)
            ]
            if len(done):
                status[name] = "already stored"
                continue
            hours = day_hours(delivery)
            needed = ["load_forecast_mw"]
            if name in FULL:
                needed += ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]
            if name != "naive_q" and self.fundamentals.reindex(hours)[needed].isna().any().any():
                status[name] = "skipped: forecasts for the delivery day not published"
                continue
            if name in OWN and (self.own is None
                                or self.own.reindex(hours)[WIND_COLUMNS].isna().any().any()):
                status[name] = "skipped: no weather forecast"
                continue
            try:                  # one broken model must not stop the others
                status[name] = self._forecast_one(name, delivery, issued, clock)
            except Exception as error:
                status[name] = f"failed: {type(error).__name__}: {error}"
        if len(self.journal):
            write_journal(self.journal, self.journal_dir)
        return status


def make_dataset_day(prices, fundamentals, day: str, columns: list[str]) -> pd.DataFrame:
    """Like make_dataset for one day, but hours with missing features are kept."""
    frame = build_features(prices, fundamentals, day).reindex(columns=columns)
    frame["price"] = prices.reindex(frame.index)
    return frame
