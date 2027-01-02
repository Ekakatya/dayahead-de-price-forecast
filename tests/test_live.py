import numpy as np
import pandas as pd
import pytest

from dayahead.data import day_hours
from dayahead.features import FUEL_FEATURE_COLUMNS
from dayahead.live import (
    FULL,
    MORNING,
    NO_WIND_COLUMNS,
    Live,
    Settings,
    on_time,
    read_journal,
    train_cutoff,
)
from dayahead.report import daily_scores, write_report

WIND = ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"]
SETTINGS = Settings(train_start="2023-02-01", calibration_days=4, min_calibration_days=2,
                    lear_days=300, lgbm_params={"n_estimators": 5})
MORNING_TIME = pd.Timestamp("2024-03-09 07:30", tz="UTC")


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    index = pd.date_range("2023-01-01", "2024-03-11", freq="h", tz="UTC")
    fundamentals = pd.DataFrame(
        {c: rng.uniform(1000, 5000, len(index)) for c in ["load_forecast_mw", *WIND]},
        index=index,
    )
    for column in FUEL_FEATURE_COLUMNS:
        fundamentals[column] = rng.uniform(1, 2, len(index))
    return pd.Series(rng.normal(80, 10, len(index)), index=index), fundamentals


def test_weekly_cutoff_and_deadline():
    assert train_cutoff("2024-03-12") == "2024-03-10"        # issued Monday
    assert train_cutoff("2024-03-11") == "2024-03-03"        # issued Sunday
    assert on_time("2024-03-10", MORNING_TIME)
    assert not on_time("2024-03-10", pd.Timestamp("2024-03-09 19:00", tz="UTC"))
    assert not any("wind" in c or "solar" in c or "residual" in c for c in NO_WIND_COLUMNS)


def test_morning_then_evening_run(market, tmp_path):
    prices, fundamentals = market
    prices = prices.iloc[: prices.index.searchsorted(day_hours("2024-03-10")[0])]
    unpublished = fundamentals.copy()
    unpublished.loc[day_hours("2024-03-10"), WIND] = np.nan
    folders = (tmp_path / "models", tmp_path / "journal")

    status = Live(prices, unpublished, *folders, SETTINGS).forecast("2024-03-10", MORNING_TIME)
    assert all(status[name] == "stored" for name in MORNING)
    assert all(status[name].startswith("skipped") for name in FULL)

    evening = pd.Timestamp("2024-03-09 19:00", tz="UTC")
    live = Live(prices, fundamentals, *folders, SETTINGS)
    status = live.forecast("2024-03-10", evening)
    assert all(status[name] == "already stored" for name in MORNING)
    assert all(status[name] == "stored (late)" for name in FULL)

    journal = read_journal(tmp_path / "journal")
    rows = journal[journal["kind"] == "live"]
    assert len(rows) == 6 * 24
    assert rows[["q05", "q50", "q95"]].notna().all().all()
    assert daily_scores(journal, prices).empty          # prices of the delivery day unknown


def test_scores_appear_with_the_prices(market, tmp_path):
    prices, fundamentals = market
    known = prices.iloc[: prices.index.searchsorted(day_hours("2024-03-10")[0])]
    live = Live(known, fundamentals, tmp_path / "models", tmp_path / "journal", SETTINGS)
    live.forecast("2024-03-10", MORNING_TIME)
    scores = daily_scores(live.journal, prices)
    assert len(scores) == 6
    assert scores["on_time"].all()
    write_report(live.journal, prices, tmp_path / "report")
    assert (tmp_path / "report" / "last_day.png").exists()


def test_shadow_models_run_before_the_wind_forecast_is_published(market, tmp_path):
    prices, fundamentals = market
    prices = prices.iloc[: prices.index.searchsorted(day_hours("2024-03-10")[0])]
    unpublished = fundamentals.copy()
    unpublished.loc[day_hours("2024-03-10"), WIND] = np.nan
    live = Live(prices, unpublished, tmp_path / "models", tmp_path / "journal", SETTINGS,
                own_wind=fundamentals[WIND])
    status = live.forecast("2024-03-10", MORNING_TIME)
    assert status["lgbm_own"] == status["lear_own"] == "stored"
    assert status["lear"].startswith("skipped")
