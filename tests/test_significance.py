import numpy as np
import pandas as pd
import pytest

from dayahead.significance import bootstrap_ci, daily_loss, diebold_mariano, holm


def test_daily_loss_is_one_number_per_local_day():
    # 23:00 UTC on 31 Dec is already 1 January in Berlin
    index = pd.date_range("2023-12-31 22:00", periods=3, freq="h", tz="UTC")
    actual = pd.Series([10.0, 20.0, 30.0], index=index)
    quantiles = pd.DataFrame({0.5: [12.0, 21.0, 27.0]}, index=index)

    mae = daily_loss(actual, quantiles, "mae")

    assert list(mae) == pytest.approx([2.0, 2.0])
    assert list(daily_loss(actual, quantiles, "pinball")) == pytest.approx([1.0, 1.0])


def test_dm_finds_a_clear_difference_and_ignores_pure_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 365)

    statistic, p_value = diebold_mariano(noise - 1.0)
    assert statistic < 0 and p_value < 0.001
    assert diebold_mariano(noise - noise.mean())[1] == pytest.approx(1.0)


def test_dm_without_variation_or_data_is_undefined():
    assert np.isnan(diebold_mariano(np.zeros(100))[1])
    assert np.isnan(diebold_mariano([1.0, 2.0])[1])


def test_dm_is_more_careful_when_days_depend_on_each_other():
    rng = np.random.default_rng(1)
    runs = np.repeat(rng.normal(0.3, 1, 52), 7)       # the same value for a whole week
    assert diebold_mariano(runs, lags=7)[1] > diebold_mariano(runs, lags=0)[1]


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    d = np.random.default_rng(2).normal(-2, 1, 200)
    low, high = bootstrap_ci(d)

    assert low < d.mean() < high < 0
    assert bootstrap_ci(d) == (low, high)


def test_holm_adjusts_in_order_of_the_p_values():
    assert list(holm([0.04, 0.01, 0.03])) == pytest.approx([0.06, 0.03, 0.06])
