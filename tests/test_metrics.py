"""Metric formulas (metrics.py), checked against hand-calculated values.

- MAE and RMSE
- bias (ME): sign convention, positive = forecast too high
- rMAE relative to a reference forecast
- pinball loss: asymmetric penalty at the 0.9 quantile, equals MAE / 2 at the median
"""

import pytest

from dayahead.metrics import mae, me, pinball_loss, rmae, rmse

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
