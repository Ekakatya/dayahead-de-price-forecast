import numpy as np
import pandas as pd

from dayahead.evaluation import check_version, diebold_mariano


def score(**model):
    base = {"MAE": 13.0, "RMSE": 26.0, "pinball": 4.0, "cover50": 0.5, "cover90": 0.9} | model
    naive = {"MAE": 28.0, "RMSE": 44.0, "pinball": 9.0, "cover50": 0.48, "cover90": 0.87}
    return pd.DataFrame({"naive_q": naive, "m": base}).T


CHAMPION = pd.Series({"MAE": 14.0, "RMSE": 26.0, "pinball": 4.2})


def test_better_model_is_accepted():
    assert check_version(score(), "m", CHAMPION)[0]


def test_model_worse_than_champion_is_rejected():
    assert not check_version(score(pinball=4.3), "m", CHAMPION)[0]


def test_dishonest_intervals_are_rejected():
    assert not check_version(score(cover90=0.80), "m", CHAMPION)[0]


def test_model_worse_than_benchmark_is_rejected():
    assert not check_version(score(MAE=30.0), "m")[0]


def test_rmse_growth_only_warns():
    accepted, checks = check_version(score(RMSE=28.0), "m", CHAMPION)
    assert accepted
    assert "WARN" in [status for status, _ in checks]


def test_diebold_mariano_direction():
    rng = np.random.default_rng(0)
    old = pd.Series(rng.normal(5, 1, 300))
    new = old - 0.5 + pd.Series(rng.normal(0, 0.2, 300))
    assert diebold_mariano(new, old) < 0.01
    assert diebold_mariano(old, new) > 0.99
