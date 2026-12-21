import numpy as np
import pandas as pd
import pytest

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.features import (
    ALL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    build_features,
    make_dataset,
)

T = "2026-12-10"      # target day; day number 39 if 1 Nov 2026 is day 0
REFERENCE_DAY = pd.Timestamp("2026-11-01")


def local_index(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", tz=LOCAL_TZ).tz_convert("UTC")


def day_number(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert(LOCAL_TZ)
    return np.asarray((local.normalize().tz_localize(None) - REFERENCE_DAY).days)


def make_prices(start: str, end: str) -> pd.Series:
    """price = 100 * day number + local hour, so every value tells where it comes from."""
    idx = local_index(start, end)
    hour = np.asarray(idx.tz_convert(LOCAL_TZ).hour)
    return pd.Series(100.0 * day_number(idx) + hour, index=idx)


def make_fundamentals(start: str, end: str) -> pd.DataFrame:
    """load = 50000 + day number + 10 * local hour; solar 1000, onshore 2000, offshore 500."""
    idx = local_index(start, end)
    hour = np.asarray(idx.tz_convert(LOCAL_TZ).hour)
    return pd.DataFrame(
        {
            "load_forecast_mw": 50000.0 + day_number(idx) + 10.0 * hour,
            "solar_mw": 1000.0,
            "wind_onshore_mw": 2000.0,
            "wind_offshore_mw": 500.0,
        },
        index=idx,
    )


def at(frame: pd.DataFrame, local_time: str) -> pd.Series:
    return frame.loc[pd.Timestamp(local_time, tz=LOCAL_TZ)]


@pytest.fixture
def data():
    return make_prices("2026-11-01", "2026-12-31 23:00"), make_fundamentals(
        "2026-11-01", "2026-12-31 23:00"
    )


# --- values checked against hand calculation ---


def test_price_features_by_hand(data):
    prices, fundamentals = data
    row = at(build_features(prices, fundamentals, T), "2026-12-10 10:00")
    assert row["price_lag_1d"] == 3810        # 9 Dec (day 38), hour 10
    assert row["price_lag_2d"] == 3710
    assert row["price_lag_3d"] == 3610
    assert row["price_lag_7d"] == 3210        # 3 Dec (day 32)
    assert row["price_mean_1d"] == 3811.5     # mean of 3800 ... 3823
    assert row["price_min_1d"] == 3800
    assert row["price_max_1d"] == 3823
    assert row["price_same_hour_mean_7d"] == 3510   # days 32..38 -> mean day 35


def test_fundamental_features_by_hand(data):
    prices, fundamentals = data
    features = build_features(prices, fundamentals, T)
    row = at(features, "2026-12-10 10:00")
    assert row["load_forecast_mw"] == 50139   # 50000 + 39 + 10 * 10
    assert row["wind_total_mw"] == 2500
    assert row["residual_load_mw"] == 46639   # 50139 - 1000 - 2500
    assert row["residual_load_change_1d"] == 1    # one day later, load is 1 higher
    assert row["residual_load_change_7d"] == 7
    assert row["residual_load_ramp_1h"] == 10     # load rises 10 per hour

    # first hour of the day: the previous hour is the last hour of the previous day
    first = at(features, "2026-12-10 00:00")
    assert first["residual_load_ramp_1h"] == -229   # 46539 - 46768


# --- calendar ---


@pytest.mark.parametrize(
    "day, holiday, weekday",
    [
        ("2026-12-25", 1, 4),    # Christmas Day, Friday
        ("2026-12-24", 0, 3),    # Christmas Eve is not a public holiday in all of Germany
        ("2026-10-03", 1, 5),    # German Unity Day, Saturday
        ("2026-12-10", 0, 3),    # ordinary Thursday
    ],
)
def test_calendar_features(day, holiday, weekday):
    prices = make_prices("2026-10-01", "2026-12-31 23:00")
    fundamentals = make_fundamentals("2026-10-01", "2026-12-31 23:00")
    features = build_features(prices, fundamentals, day)
    assert set(features["is_public_holiday"]) == {holiday}
    assert set(features["day_of_week"]) == {weekday}
    assert set(features["month"]) == {int(day[5:7])}
    assert list(features["hour"]) == list(range(24))
    assert set(features["is_dst_day"]) == {0}


def test_calendar_on_the_25_hour_day():
    prices = make_prices("2026-10-01", "2026-12-31 23:00")
    fundamentals = make_fundamentals("2026-10-01", "2026-12-31 23:00")
    features = build_features(prices, fundamentals, "2026-10-25")
    assert list(features["hour"]) == [0, 1, 2] + list(range(2, 24))   # hour 2 appears twice
    assert set(features["is_dst_day"]) == {1}


# --- completeness and missing data ---


def test_features_are_complete_when_history_is_complete(data):
    prices, fundamentals = data
    features = build_features(prices, fundamentals, T)
    assert list(features.columns) == ALL_FEATURE_COLUMNS
    assert len(features) == 24
    assert not features.isna().any().any()


@pytest.mark.parametrize(
    "day, n_hours",
    [("2026-03-29", 23), ("2026-03-30", 24), ("2026-10-25", 25), ("2026-10-26", 24)],
)
def test_features_are_complete_around_dst(day, n_hours):
    prices = make_prices("2026-03-01", "2026-11-15 23:00")
    fundamentals = make_fundamentals("2026-03-01", "2026-11-15 23:00")
    features = build_features(prices, fundamentals, day)
    assert len(features) == n_hours
    assert not features.isna().any().any()


def test_missing_input_gives_nan_not_a_guess(data):
    prices, fundamentals = data
    gap = day_hours("2026-12-09")                       # the previous day is missing
    prices = prices[~prices.index.isin(gap)]
    features = build_features(prices, fundamentals, T)
    assert features["price_lag_1d"].isna().all()
    assert features["price_mean_1d"].isna().all()
    assert features["price_same_hour_mean_7d"].isna().all()
    assert not features["price_lag_2d"].isna().any()    # other days are unaffected


# --- no information from the future ---


def test_features_do_not_depend_on_prices_from_the_target_day_on(data):
    prices, fundamentals = data
    tampered = prices.copy()
    tampered[tampered.index >= day_hours(T)[0]] += 1000.0
    pd.testing.assert_frame_equal(
        build_features(prices, fundamentals, T), build_features(tampered, fundamentals, T)
    )


def test_features_do_not_depend_on_forecasts_after_the_target_day(data):
    prices, fundamentals = data
    tampered = fundamentals.copy()
    tampered[tampered.index > day_hours(T)[-1]] *= 2.0
    pd.testing.assert_frame_equal(
        build_features(prices, fundamentals, T), build_features(prices, tampered, T)
    )


# --- training table ---


def test_dataset_label_is_the_real_price(data):
    prices, fundamentals = data
    dataset = make_dataset(prices, fundamentals, "2026-12-05", "2026-12-10")
    assert len(dataset) == 6 * 24
    assert list(dataset.columns) == FEATURE_COLUMNS + ["price"]
    pd.testing.assert_series_equal(
        dataset["price"], prices.reindex(dataset.index), check_names=False
    )


def test_dataset_drops_hours_with_missing_values(data):
    prices, fundamentals = data
    broken = fundamentals.copy()
    broken.loc[day_hours("2026-12-07")[5], "solar_mw"] = np.nan
    dataset = make_dataset(prices, broken, "2026-12-05", "2026-12-10")
    # lost: that hour, the next hour (its ramp needs the previous hour) and the same hour the
    # next day (its change versus yesterday needs this hour)
    assert len(dataset) == 6 * 24 - 3


def test_dataset_features_never_use_the_future(data):
    prices, fundamentals = data
    tampered = prices.copy()
    tampered[tampered.index.isin(day_hours("2026-12-08"))] += 1000.0

    base = make_dataset(prices, fundamentals, "2026-12-05", "2026-12-10")
    changed = make_dataset(tampered, fundamentals, "2026-12-05", "2026-12-10")
    early = base.index <= day_hours("2026-12-08")[-1]

    # up to and including the tampered day the features are identical ...
    pd.testing.assert_frame_equal(
        base.loc[early, FEATURE_COLUMNS], changed.loc[early, FEATURE_COLUMNS]
    )
    # ... while the label of that day and the lag features of later days did change
    assert not base.loc[early, "price"].equals(changed.loc[early, "price"])
    assert not base.loc[~early, FEATURE_COLUMNS].equals(changed.loc[~early, FEATURE_COLUMNS])


# --- robust price history (v04) ---


def test_robust_price_features_by_hand(data):
    prices, fundamentals = data
    row = at(build_features(prices, fundamentals, T), "2026-12-10 10:00")
    assert row["price_median_7d"] == 3511.5              # median of days 32..38 (168 values)
    assert row["price_median_30d"] == 2361.5             # median of days 9..38 (720 values)
    assert row["price_same_hour_median_7d"] == 3510      # hour 10 of days 32..38
    assert row["price_excess_1d"] == 300.0               # 3811.5 (mean of 9 Dec) - 3511.5


def test_robust_features_hardly_move_when_one_hour_spikes(data):
    prices, fundamentals = data
    spiked = prices.copy()
    spiked[pd.Timestamp("2026-12-04 10:00", tz=LOCAL_TZ)] = 99999.0
    before = at(build_features(prices, fundamentals, T), "2026-12-10 10:00")
    after = at(build_features(spiked, fundamentals, T), "2026-12-10 10:00")

    assert after["price_median_7d"] - before["price_median_7d"] == 1.0           # one rank up
    assert after["price_same_hour_median_7d"] == 3610                            # 3210 ... 99999
    assert after["price_same_hour_mean_7d"] - before["price_same_hour_mean_7d"] > 10000


def test_robust_medians_need_at_least_half_of_their_hours(data):
    prices, fundamentals = data

    def row_without(days):
        hours = day_hours(days[0]).append([day_hours(day) for day in days[1:]])
        features = build_features(prices[~prices.index.isin(hours)], fundamentals, T)
        return at(features, "2026-12-10 10:00")

    three_days_missing = row_without(["2026-12-03", "2026-12-04", "2026-12-05"])   # 4 of 7 left
    assert not pd.isna(three_days_missing["price_median_7d"])
    assert not pd.isna(three_days_missing["price_same_hour_median_7d"])

    four_days_missing = row_without(["2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"])
    assert pd.isna(four_days_missing["price_median_7d"])                           # 3 of 7 left
    assert pd.isna(four_days_missing["price_same_hour_median_7d"])


def test_dataset_only_drops_hours_missing_in_the_columns_it_uses(data):
    prices, fundamentals = data
    # from 8 Nov the 7-day lags exist, but the 30-day median needs half a month of history
    base = make_dataset(prices, fundamentals, "2026-11-08", "2026-11-20")
    robust = make_dataset(prices, fundamentals, "2026-11-08", "2026-11-20", ALL_FEATURE_COLUMNS)
    assert list(base.columns) == FEATURE_COLUMNS + ["price"]
    assert list(robust.columns) == ALL_FEATURE_COLUMNS + ["price"]
    assert len(base) == 13 * 24
    # the 30-day window of 16 Nov holds the 25-hour day of 25 Oct (721 hours), so it is just
    # below half known; from 17 Nov on it is enough
    assert len(robust) == 4 * 24


def test_robust_dataset_features_never_use_the_future(data):
    prices, fundamentals = data
    tampered = prices.copy()
    tampered[tampered.index.isin(day_hours("2026-12-08"))] += 1000.0

    base = make_dataset(prices, fundamentals, "2026-12-05", "2026-12-10", ALL_FEATURE_COLUMNS)
    changed = make_dataset(tampered, fundamentals, "2026-12-05", "2026-12-10", ALL_FEATURE_COLUMNS)
    early = base.index <= day_hours("2026-12-08")[-1]

    pd.testing.assert_frame_equal(
        base.loc[early, ALL_FEATURE_COLUMNS], changed.loc[early, ALL_FEATURE_COLUMNS]
    )
    later_base, later_changed = base.loc[~early], changed.loc[~early]
    assert not later_base[ALL_FEATURE_COLUMNS].equals(later_changed[ALL_FEATURE_COLUMNS])
