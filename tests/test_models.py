import json

import numpy as np
import pandas as pd
import pytest

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.features import ALL_FEATURE_COLUMNS
from dayahead.models import (
    QUANTILES,
    AsinhTransform,
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
    seasonal_naive,
)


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


def test_lag_benchmarks_have_only_the_median_as_a_quantile_forecast():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    quantiles = naive().predict_quantiles(prices, "2026-12-10")
    assert list(quantiles.columns) == [0.5]
    pd.testing.assert_series_equal(
        quantiles[0.5], naive().predict(prices, "2026-12-10"), check_names=False
    )


# --- historical-error quantiles ---


def steps_prices() -> pd.Series:
    """Daily price changes cycle through -20, -10, 0, 10, 20 (the same for all 24 hours)."""
    idx = pd.date_range("2026-05-01", "2026-09-30 23:00", freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    day = np.asarray((idx.tz_convert(LOCAL_TZ).normalize().tz_localize(None)
                      - pd.Timestamp("2026-05-01")).days)
    changes = np.array([-20, -10, 0, 10, 20])[day % 5]
    daily_level = pd.Series(changes).groupby(day).first().cumsum() + 100.0
    return pd.Series(daily_level.reindex(day).to_numpy(), index=idx)


def test_historical_error_quantiles_by_hand():
    prices = steps_prices()
    model = HistoricalErrorQuantiles(naive())          # window of 90 days = 18 full cycles
    forecast = model.predict_quantiles(prices, "2026-09-20")

    point = prices[pd.Timestamp("2026-09-19 12:00", tz=LOCAL_TZ)]    # naive forecast
    # the errors are 18 times each of -20, -10, 0, 10, 20, so the quantiles are known
    expected = [-20, -20, -10, 0, 10, 20, 20]
    assert list(forecast.columns) == list(QUANTILES)
    assert len(forecast) == 24
    row = forecast.loc[pd.Timestamp("2026-09-20 12:00", tz=LOCAL_TZ)]
    assert list(row - point) == expected


def test_historical_error_quantiles_need_enough_history():
    prices = steps_prices()
    prices = prices[prices.index >= pd.Timestamp("2026-09-01", tz=LOCAL_TZ)]   # only 19 days
    forecast = HistoricalErrorQuantiles(naive()).predict_quantiles(prices, "2026-09-20")
    assert forecast.isna().all().all()


def test_historical_error_quantiles_ignore_the_target_day_and_later():
    prices = steps_prices()
    tampered = prices.copy()
    tampered[tampered.index >= day_hours("2026-09-20")[0]] += 1000.0
    # a short window, so that one leaked observation would visibly move the quantiles
    model = HistoricalErrorQuantiles(seasonal_naive(), window_days=10, min_errors=5)
    pd.testing.assert_frame_equal(
        model.predict_quantiles(prices, "2026-09-20"),
        model.predict_quantiles(tampered, "2026-09-20"),
    )


# --- quantile LightGBM ---


def lightgbm_data():
    """Price depends on the residual load (plus noise), so the model has something to learn."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-04-01", "2026-09-30 23:00", freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    n = len(idx)
    hour = np.asarray(idx.tz_convert(LOCAL_TZ).hour)
    noise = rng.normal(0, 1500, n)
    fundamentals = pd.DataFrame(
        {
            "load_forecast_mw": 50000 + 8000 * np.sin(hour / 24 * 2 * np.pi) + noise,
            "solar_mw": np.clip(rng.normal(5000, 3000, n), 0, None),
            "wind_onshore_mw": np.clip(rng.normal(12000, 6000, n), 0, None),
            "wind_offshore_mw": 2000.0,
        },
        index=idx,
    )
    residual = fundamentals["load_forecast_mw"] - fundamentals[
        ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]
    ].sum(axis=1)
    prices = pd.Series(40 + 0.004 * residual + rng.normal(0, 3, n), index=idx)
    return prices, fundamentals


SMALL_MODEL = {"n_estimators": 60, "num_leaves": 8, "min_child_samples": 20}


def known_before(prices: pd.Series, day: str) -> pd.Series:
    return prices.iloc[: prices.index.searchsorted(day_hours(day)[0])]


def test_lightgbm_quantiles_have_the_right_shape_and_never_cross():
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    quantiles = model.predict_quantiles(known_before(prices, "2026-09-10"), "2026-09-10")
    assert list(quantiles.columns) == list(QUANTILES)
    assert len(quantiles) == 24
    assert not quantiles.isna().any().any()
    assert (np.diff(quantiles.to_numpy(), axis=1) >= 0).all()


def test_lightgbm_learns_the_relationship_and_beats_naive():
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model_errors, naive_errors, inside = [], [], []
    for day in pd.date_range("2026-09-05", "2026-09-25").strftime("%Y-%m-%d"):
        known = known_before(prices, day)
        quantiles = model.predict_quantiles(known, day)
        actual = prices.reindex(quantiles.index)
        model_errors.append((quantiles[0.5] - actual).abs().mean())
        naive_errors.append((naive().predict(known, day) - actual).abs().mean())
        inside.append(((actual >= quantiles[0.05]) & (actual <= quantiles[0.95])).mean())
    assert np.mean(model_errors) < 0.5 * np.mean(naive_errors)
    assert 0.8 <= np.mean(inside) <= 1.0          # the 90% interval is roughly honest


def test_lightgbm_gives_no_forecast_for_hours_with_missing_inputs():
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    known = known_before(prices, "2026-09-10")
    known = known[~known.index.isin(day_hours("2026-09-09"))]    # the previous day is missing
    assert model.predict_quantiles(known, "2026-09-10").isna().all().all()


def test_lightgbm_must_be_fitted_before_predicting():
    prices, fundamentals = lightgbm_data()
    with pytest.raises(RuntimeError):
        QuantileLightGBM(fundamentals).predict_quantiles(prices, "2026-09-10")


def test_lightgbm_save_and_load_give_the_same_forecasts(tmp_path):
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model.save(tmp_path / "model")
    restored = QuantileLightGBM.load(tmp_path / "model", fundamentals)

    known = known_before(prices, "2026-09-10")
    pd.testing.assert_frame_equal(
        model.predict_quantiles(known, "2026-09-10"),
        restored.predict_quantiles(known, "2026-09-10"),
    )
    assert restored.describe()["quantiles"] == list(QUANTILES)


# --- rolling calibration ---


class ConstantQuantiles:
    """A stand-in model that always forecasts the same value for every quantile."""

    name = "constant_q"

    def __init__(self, value: float = 100.0):
        self.value = value

    def predict_quantiles(self, prices, target_date):
        return pd.DataFrame(self.value, index=day_hours(target_date), columns=list(QUANTILES))


def cyclic_misses_prices() -> pd.Series:
    """Price = 100 + a miss that cycles through -20, -10, 0, 10, 20 from day to day."""
    idx = pd.date_range("2026-05-01", "2026-09-30 23:00", freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    local = idx.tz_convert(LOCAL_TZ).normalize().tz_localize(None)
    day = np.asarray((local - pd.Timestamp("2026-05-01")).days)
    return pd.Series(100.0 + np.array([-20, -10, 0, 10, 20])[day % 5], index=idx)


def test_calibration_shifts_each_quantile_by_the_recent_misses():
    prices = cyclic_misses_prices()
    model = RollingCalibration(ConstantQuantiles(), out_of_sample_from="2026-05-01")
    forecast = model.predict_quantiles(prices, "2026-09-20")

    # the last 90 days hold 18 cycles, so the quantiles of the misses are known by hand
    expected = [-20, -20, -10, 0, 10, 20, 20]
    assert list(forecast.columns) == list(QUANTILES)
    assert len(forecast) == 24
    assert list(forecast.iloc[0] - 100.0) == expected


def test_calibration_returns_the_base_forecast_without_enough_out_of_sample_days():
    prices = cyclic_misses_prices()
    model = RollingCalibration(ConstantQuantiles(), out_of_sample_from="2026-09-10")   # 10 days
    forecast = model.predict_quantiles(prices, "2026-09-20")
    base_forecast = ConstantQuantiles().predict_quantiles(prices, "2026-09-20")
    pd.testing.assert_frame_equal(forecast, base_forecast)


def test_calibration_ignores_the_target_day_and_later():
    prices = cyclic_misses_prices()
    tampered = prices.copy()
    tampered[tampered.index >= day_hours("2026-09-20")[0]] += 1000.0
    # a short window, so that one leaked day would visibly move the quantiles
    def calibrated(history):
        model = RollingCalibration(
            ConstantQuantiles(), out_of_sample_from="2026-05-01", window_days=10, min_days=5
        )
        return model.predict_quantiles(history, "2026-09-20")

    pd.testing.assert_frame_equal(calibrated(prices), calibrated(tampered))


def test_calibration_repairs_intervals_that_are_too_narrow_after_a_regime_change():
    prices, fundamentals = lightgbm_data()
    rng = np.random.default_rng(5)
    changed = prices.copy()
    late = changed.index >= day_hours("2026-09-01")[0]
    changed[late] += rng.normal(0, 10, late.sum()) + 15      # more noise and a higher level

    base = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    calibrated = RollingCalibration(
        base, out_of_sample_from="2026-09-01", window_days=14, min_days=7
    )

    def coverage_90(model):
        shares = []
        for day in pd.date_range("2026-09-10", "2026-09-29").strftime("%Y-%m-%d"):
            quantiles = model.predict_quantiles(known_before(changed, day), day)
            actual = changed.reindex(quantiles.index)
            shares.append(((actual >= quantiles[0.05]) & (actual <= quantiles[0.95])).mean())
        return np.mean(shares)

    assert coverage_90(calibrated) > coverage_90(base) + 0.05
    assert coverage_90(calibrated) > 0.8


def test_calibration_can_be_saved_and_loaded(tmp_path):
    prices, fundamentals = lightgbm_data()
    base = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model = RollingCalibration(base, out_of_sample_from="2026-09-01", window_days=10, min_days=5)
    model.save(tmp_path / "model")
    restored = RollingCalibration.load(tmp_path / "model", fundamentals)

    known = known_before(prices, "2026-09-20")
    pd.testing.assert_frame_equal(
        model.predict_quantiles(known, "2026-09-20"),
        restored.predict_quantiles(known, "2026-09-20"),
    )
    assert restored.describe()["window_days"] == 10


# --- asinh target transformation ---


def test_asinh_transform_by_hand():
    transform = AsinhTransform(a=50.0, b=20.0)
    assert transform.forward(50.0) == 0.0                           # the median maps to zero
    one_step = 50.0 + 20.0 * np.sinh(1.0)                           # = 73.504...
    assert transform.forward(one_step) == pytest.approx(1.0)
    assert transform.inverse(1.0) == pytest.approx(one_step)


def test_asinh_transform_is_monotone_invertible_and_compresses_spikes():
    transform = AsinhTransform(a=50.0, b=20.0)
    prices = np.array([-500.0, -20.0, 0.0, 50.0, 120.0, 400.0, 936.0])
    z = transform.forward(prices)
    assert (np.diff(z) > 0).all()                                    # order is preserved
    np.testing.assert_allclose(transform.inverse(z), prices, atol=1e-9)   # and it can be undone
    # a rise from 400 to 936 EUR/MWh counts for much less than the rise from 50 to 120
    assert z[-1] - z[-2] < z[4] - z[3]


def test_asinh_transform_is_fitted_on_median_and_mad_of_the_prices():
    # median 30; absolute deviations 20, 10, 0, 10, 70
    transform = AsinhTransform.fit([10, 20, 30, 40, 100])
    assert transform.a == 30.0
    assert transform.b == 10.0                                       # median absolute deviation


def test_lightgbm_with_asinh_target_forecasts_in_prices_and_beats_naive():
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL, target_transform="asinh").fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model_errors, naive_errors = [], []
    for day in pd.date_range("2026-09-05", "2026-09-25").strftime("%Y-%m-%d"):
        known = known_before(prices, day)
        quantiles = model.predict_quantiles(known, day)
        actual = prices.reindex(quantiles.index)
        assert (np.diff(quantiles.to_numpy(), axis=1) >= 0).all()
        model_errors.append((quantiles[0.5] - actual).abs().mean())
        naive_errors.append((naive().predict(known, day) - actual).abs().mean())
    assert np.mean(model_errors) < 0.5 * np.mean(naive_errors)       # the scale is EUR/MWh again


def test_asinh_model_can_be_saved_and_loaded(tmp_path):
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL, target_transform="asinh").fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model.save(tmp_path / "model")
    restored = QuantileLightGBM.load(tmp_path / "model", fundamentals)

    known = known_before(prices, "2026-09-10")
    pd.testing.assert_frame_equal(
        model.predict_quantiles(known, "2026-09-10"),
        restored.predict_quantiles(known, "2026-09-10"),
    )
    assert restored.describe()["target_transform"]["name"] == "asinh"


def test_models_saved_before_the_transformation_existed_still_load(tmp_path):
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    model.save(tmp_path / "model")
    meta_path = tmp_path / "model" / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["target_transform"]                    # the way v01 and v02 were saved
    meta_path.write_text(json.dumps(meta))

    restored = QuantileLightGBM.load(tmp_path / "model", fundamentals)
    known = known_before(prices, "2026-09-10")
    pd.testing.assert_frame_equal(
        model.predict_quantiles(known, "2026-09-10"),
        restored.predict_quantiles(known, "2026-09-10"),
    )
    assert restored.describe()["target_transform"] is None


# --- feature sets ---


def test_lightgbm_can_use_the_robust_feature_set_and_keeps_it_when_saved(tmp_path):
    prices, fundamentals = lightgbm_data()
    model = QuantileLightGBM(
        fundamentals, params=SMALL_MODEL, feature_columns=ALL_FEATURE_COLUMNS
    ).fit(prices, "2026-05-10", "2026-08-31")
    assert model.describe()["features"] == ALL_FEATURE_COLUMNS

    model.save(tmp_path / "model")
    restored = QuantileLightGBM.load(tmp_path / "model", fundamentals)
    known = known_before(prices, "2026-09-10")
    pd.testing.assert_frame_equal(
        model.predict_quantiles(known, "2026-09-10"),
        restored.predict_quantiles(known, "2026-09-10"),
    )
    assert restored.describe()["features"] == ALL_FEATURE_COLUMNS


def test_base_model_still_forecasts_when_only_the_robust_inputs_are_missing():
    prices, fundamentals = lightgbm_data()
    base = QuantileLightGBM(fundamentals, params=SMALL_MODEL).fit(
        prices, "2026-04-10", "2026-08-31"
    )
    robust = QuantileLightGBM(
        fundamentals, params=SMALL_MODEL, feature_columns=ALL_FEATURE_COLUMNS
    ).fit(prices, "2026-05-10", "2026-08-31")

    short = prices[prices.index >= day_hours("2026-09-08")[0]]       # 12 days of history only
    known = known_before(short, "2026-09-20")
    assert not base.predict_quantiles(known, "2026-09-20").isna().any().any()
    assert robust.predict_quantiles(known, "2026-09-20").isna().all().all()    # no 30-day median
