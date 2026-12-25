import numpy as np
import pandas as pd
import pytest

from dayahead.data import day_hours
from dayahead.lear import LEAR, by_day

INDEX = pd.date_range("2022-12-01", "2024-04-15", freq="h", tz="UTC")
SMALL = {"calibration_days": 300, "error_days": 3, "min_errors": 2}


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    fundamentals = pd.DataFrame(
        {c: rng.uniform(1000, 5000, len(INDEX))
         for c in ["load_forecast_mw", "solar_mw", "wind_onshore_mw", "wind_offshore_mw"]},
        index=INDEX,
    )
    renewables = fundamentals.drop(columns="load_forecast_mw").sum(axis=1)
    net = fundamentals["load_forecast_mw"] - renewables
    return pd.Series(net / 50 + rng.normal(0, 2, len(INDEX)), index=INDEX), fundamentals


def test_uses_the_forecast_of_the_target_day(market):
    prices, fundamentals = market
    result = LEAR(fundamentals, **SMALL).predict_quantiles(prices, "2024-03-10")
    error = (result[0.5] - prices.reindex(result.index)).abs().mean()
    assert error < prices.std() / 2
    assert (result[0.05] <= result[0.95]).all()


def test_future_prices_change_nothing(market):
    prices, fundamentals = market
    changed = prices.copy()
    changed.loc[day_hours("2024-03-10")[0]:] = 9999.0
    pd.testing.assert_frame_equal(
        LEAR(fundamentals, **SMALL).predict_quantiles(prices, "2024-03-10"),
        LEAR(fundamentals, **SMALL).predict_quantiles(changed, "2024-03-10"),
    )


def test_clock_change_days(market):
    prices, fundamentals = market
    model = LEAR(fundamentals, **SMALL)
    assert model.predict(prices, "2024-03-31").notna().sum() == 23
    assert by_day(prices).loc["2024-03-31"].notna().all()
