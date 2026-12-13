import pandas as pd
import pytest

from dayahead.metrics import (
    coverage,
    interval_width,
    mae,
    me,
    mean_pinball,
    pinball_loss,
    rmae,
    rmse,
)

# hand calculation: errors (forecast - actual) are [2, -2, 5]
Y = [10, 20, 30]
F = [12, 18, 35]


def test_mae():
    assert mae(Y, F) == pytest.approx(3.0)            # (2 + 2 + 5) / 3


def test_rmse():
    assert rmse(Y, F) == pytest.approx(11 ** 0.5)     # sqrt((4 + 4 + 25) / 3)


def test_me_is_forecast_minus_actual():
    assert me(Y, F) == pytest.approx(5 / 3)           # (2 - 2 + 5) / 3, positive = too high


def test_rmae():
    # model MAE = 1, reference MAE = 2 -> half the error of the reference
    assert rmae([10, 20], [11, 21], [12, 22]) == pytest.approx(0.5)


def test_pinball_penalises_underprediction_more_for_high_quantile():
    # actual 100; 0.9-quantile forecast 90 (too low): 0.9 * 10 = 9
    assert pinball_loss([100], [90], 0.9) == pytest.approx(9.0)
    # forecast 110 (too high): (0.9 - 1) * (100 - 110) = 1
    assert pinball_loss([100], [110], 0.9) == pytest.approx(1.0)
    assert pinball_loss([100, 100], [90, 110], 0.9) == pytest.approx(5.0)


def test_pinball_at_median_is_half_of_mae():
    assert pinball_loss(Y, F, 0.5) == pytest.approx(mae(Y, F) / 2)


def test_coverage_counts_observations_inside_the_interval():
    # 1 and 2 are inside [0, 2] (borders count), 3 is outside [5, 6], 4 is inside [0, 10]
    assert coverage([1, 2, 3, 4], [0, 0, 5, 0], [2, 2, 6, 10]) == pytest.approx(0.75)


def test_interval_width_is_the_mean_distance_between_the_bounds():
    assert interval_width([0, 0, 5, 0], [2, 2, 6, 10]) == pytest.approx(3.75)   # (2+2+1+10)/4


def test_mean_pinball_averages_over_the_quantile_levels():
    # actual 100 twice; forecasts 90 and 110 for both levels
    quantiles = pd.DataFrame({0.1: [90.0, 110.0], 0.9: [90.0, 110.0]})
    # level 0.1: (0.1 * 10 + 0.9 * 10) / 2 = 5; level 0.9: (0.9 * 10 + 0.1 * 10) / 2 = 5
    assert mean_pinball([100, 100], quantiles) == pytest.approx(5.0)
