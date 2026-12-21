import numpy as np
import pandas as pd
import pytest

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.models import HistoricalErrorQuantiles, naive, seasonal_naive
from dayahead.validation import (
    forecasts_to_frame,
    frame_to_forecasts,
    post_spike_mask,
    run_backtest,
    run_quantile_backtest,
    score,
    score_quantiles,
)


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


def test_all_models_are_scored_on_the_same_hours():
    prices = make_prices("2026-11-01", "2026-12-31 23:00")
    # remove one day: it breaks the actual for that day and naive for the next day,
    # seasonal naive for the day 7 days later
    gap = day_hours("2026-12-05")
    prices = prices[(prices.index < gap[0]) | (prices.index > gap[-1])]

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


@pytest.mark.parametrize("day, n_hours", [("2026-03-29", 23), ("2026-10-25", 25)])
def test_backtest_has_one_row_per_real_hour_on_dst_days(day, n_hours):
    prices = make_prices("2026-03-01", "2026-11-15 23:00")
    results = run_backtest(prices, [naive(), seasonal_naive()], day, day)
    assert len(results) == n_hours


# --- quantile backtest ---


class QuantilePeeker:
    """A deliberately cheating quantile model: copies the real prices of the target day."""

    name = "peeker"

    def predict_quantiles(self, prices, target_date):
        return prices.reindex(day_hours(target_date)).to_frame(0.5)


def test_quantile_backtest_hides_the_target_day_from_models():
    prices = make_prices("2026-06-01", "2026-09-30 23:00")
    models = [QuantilePeeker()]
    actual, forecasts = run_quantile_backtest(prices, models, "2026-09-10", "2026-09-12")
    assert actual.empty and forecasts["peeker"].empty


def test_quantile_backtest_keeps_only_hours_complete_for_all_models():
    prices = make_prices("2026-06-01", "2026-09-30 23:00")
    gap = day_hours("2026-09-05")
    prices = prices[~prices.index.isin(gap)]       # actual of 5 Sep, naive of 6 Sep missing
    models = [naive(), HistoricalErrorQuantiles(naive(), min_errors=10)]
    actual, forecasts = run_quantile_backtest(prices, models, "2026-09-03", "2026-09-08")
    days = set(actual.index.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d"))
    assert {"2026-09-05", "2026-09-06"}.isdisjoint(days)
    assert len(actual) == (6 - 2) * 24
    assert all(len(frame) == len(actual) for frame in forecasts.values())


def test_score_quantiles_by_hand():
    idx = pd.date_range("2026-12-01", periods=4, freq="h", tz="UTC")
    actual = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    naive_q = pd.DataFrame({0.5: [12.0, 18.0, 35.0, 39.0]}, index=idx)      # abs errors 2, 2, 5, 1
    levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    rows = [                       # one list of quantiles per hour
        [-2, 2, 8, 11, 12, 18, 22],       # actual 10: inside the 50% interval, median +1
        [8, 12, 15, 19, 19.5, 28, 32],    # actual 20: above the 50% interval, median -1
        [18, 22, 26, 31, 34, 38, 42],     # actual 30: inside, median +1
        [28, 32, 35, 39, 39.5, 48, 52],   # actual 40: above the 50% interval, median -1
    ]
    model_q = pd.DataFrame(rows, index=idx, columns=levels)

    table = score_quantiles(actual, {"naive": naive_q, "model": model_q}, reference="naive")

    assert table.loc["naive", "rMAE"] == pytest.approx(1.0)
    assert table.loc["model", "MAE"] == pytest.approx(1.0)
    assert table.loc["model", "ME"] == pytest.approx(0.0)
    assert table.loc["model", "rMAE"] == pytest.approx(1.0 / 2.5)
    assert table.loc["model", "cover50"] == pytest.approx(0.5)             # hours 1 and 3
    assert table.loc["model", "width50"] == pytest.approx(5.25)            # (4 + 4.5 + 8 + 4.5) / 4
    assert table.loc["model", "cover90"] == pytest.approx(1.0)
    assert table.loc["model", "width90"] == pytest.approx(24.0)
    assert pd.isna(table.loc["naive", "pinball"])        # a median-only forecast has no intervals


def test_backtest_results_survive_saving_and_loading(tmp_path):
    prices = make_prices("2026-06-01", "2026-09-30 23:00")
    models = [naive(), HistoricalErrorQuantiles(naive(), min_errors=10)]
    actual, forecasts = run_quantile_backtest(prices, models, "2026-09-03", "2026-09-05")

    path = tmp_path / "results.parquet"
    forecasts_to_frame(actual, forecasts).to_parquet(path)
    actual_back, forecasts_back = frame_to_forecasts(pd.read_parquet(path))

    pd.testing.assert_series_equal(actual, actual_back, check_freq=False, check_names=False)
    assert list(forecasts_back) == list(forecasts)
    for name in forecasts:
        pd.testing.assert_frame_equal(forecasts[name], forecasts_back[name], check_freq=False)


# --- tail and echo metrics ---


def test_post_spike_mask_marks_the_days_after_a_spike_day():
    idx = pd.date_range("2026-12-01", periods=72, freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    values = np.full(72, 100.0)
    values[5] = 400.0                                    # a spike on the first day
    mask = post_spike_mask(pd.Series(values, index=idx))
    assert not mask.iloc[:24].any()
    assert mask.iloc[24:48].all()                        # the day after the spike
    assert not mask.iloc[48:].any()


def test_score_quantiles_reports_errors_on_expensive_and_post_spike_hours():
    idx = pd.date_range("2026-12-01", periods=48, freq="h", tz=LOCAL_TZ).tz_convert("UTC")
    # day 1: 20 ... 480 (a spike day), day 2: 500 ... 960
    actual = pd.Series(np.arange(1, 49) * 20.0, index=idx)
    errors = np.concatenate([np.full(24, 1.0), np.full(21, 10.0), np.full(3, 40.0)])
    model = pd.DataFrame({0.5: actual + errors}, index=idx)
    naive_q = pd.DataFrame({0.5: actual + 5.0}, index=idx)

    table = score_quantiles(actual, {"naive": naive_q, "model": model})

    assert table.loc["model", "MAE_top5"] == pytest.approx(40.0)      # the 3 dearest hours
    # day 2: (21 * 10 + 3 * 40) / 24
    assert table.loc["model", "MAE_post_spike"] == pytest.approx(13.75)
    assert table.loc["naive", "MAE_post_spike"] == pytest.approx(5.0)
