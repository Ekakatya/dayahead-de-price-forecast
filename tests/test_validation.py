import numpy as np
import pandas as pd
import pytest

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.models import naive, seasonal_naive
from dayahead.validation import run_backtest, score


def make_prices(start: str, end: str) -> pd.Series:
    idx = pd.date_range(start, end, freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    rng = np.random.default_rng(1)
    return pd.Series(rng.normal(100, 20, len(idx)), index=idx)


class Peeker:
    """A deliberately cheating model: returns the target day's real prices if it can see them."""

    name = "peeker"

    def predict(self, prices, target_date):
        return prices.reindex(day_hours(target_date))


def test_harness_hides_target_day_from_models():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    results = run_backtest(prices, [Peeker()], "2026-12-10", "2026-12-12")
    assert results.empty        # a leak-free harness gives the peeker nothing to copy


def test_forecasts_do_not_depend_on_target_day_or_later_prices():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    models = [naive(), seasonal_naive()]
    target = "2026-12-10"

    tampered = prices.copy()
    tampered[tampered.index >= day_hours(target)[0]] += 1000.0   # change actuals from target day on

    a = run_backtest(prices, models, target, target)
    b = run_backtest(tampered, models, target, target)

    pd.testing.assert_series_equal(a["naive"], b["naive"])
    pd.testing.assert_series_equal(a["seasonal_naive"], b["seasonal_naive"])
    assert not a["actual"].equals(b["actual"])     # only the scoring side changed


def test_all_models_are_scored_on_the_same_hours():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    # remove one day: it breaks the actual for that day and naive for the next day,
    # seasonal naive for the day 7 days later
    prices = prices[(prices.index < day_hours("2026-12-05")[0]) | (prices.index > day_hours("2026-12-05")[-1])]

    results = run_backtest(prices, [naive(), seasonal_naive()], "2026-12-01", "2026-12-15")

    days = results.index.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d")
    assert {"2026-12-05", "2026-12-06", "2026-12-12"}.isdisjoint(set(days))
    assert len(results) == (15 - 3) * 24
    assert not results.isna().any().any()


def test_score_by_hand():
    idx = pd.date_range("2026-12-01", periods=3, freq="h", tz="UTC")
    results = pd.DataFrame(
        {
            "actual": [10.0, 20.0, 30.0],
            "naive": [12.0, 18.0, 35.0],    # MAE 3
            "model_x": [11.0, 21.0, 31.0],  # MAE 1
        },
        index=idx,
    )
    table = score(results, reference="naive")
    assert table.loc["naive", "rMAE"] == pytest.approx(1.0)
    assert table.loc["model_x", "MAE"] == pytest.approx(1.0)
    assert table.loc["model_x", "rMAE"] == pytest.approx(1 / 3)
