import numpy as np
import pandas as pd
import pytest

from dayahead.folds import (
    AcceptanceRule,
    Candidate,
    compare,
    fold_scores,
    run_fold,
    save_run,
    verdicts,
)

LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
OFFSETS = np.array([-16.45, -12.82, -6.74, 0.0, 6.74, 12.82, 16.45])
CANDIDATES = (Candidate("old"), Candidate("new", reference="old"))


def fake_results(bias_old: float, bias_new: float) -> dict:
    """Three years of 60 days: the two models differ only in the bias of their forecasts."""
    results = {}
    for year in (2021, 2022, 2023):
        index = pd.date_range(f"{year}-03-01", periods=60 * 24, freq="h", tz="UTC")
        rng = np.random.default_rng(year)
        actual = pd.Series(50 + rng.normal(0, 10, len(index)), index=index)
        forecasts = {
            name: pd.DataFrame(50 + bias + OFFSETS[None, :].repeat(len(index), 0),
                               index=index, columns=LEVELS)
            for name, bias in (("naive", 0.0), ("old", bias_old), ("new", bias_new))
        }
        results[year] = (actual, forecasts)
    return results


def decide(results):
    rule = AcceptanceRule()
    scores = fold_scores(results)
    tests = compare(results, CANDIDATES, rule)
    return scores, tests, verdicts(scores, tests, rule)


def test_a_clearly_better_model_is_accepted():
    _, tests, decision = decide(fake_results(bias_old=10, bias_new=0))

    assert decision.loc[0, "accepted"]
    assert decision.loc[0, "change_pct"] < 0
    assert set(tests["period"]) == {"rule", "2021", "2022", "2023"}


def test_a_worse_model_is_rejected():
    _, _, decision = decide(fake_results(bias_old=0, bias_new=10))

    assert not decision.loc[0, "accepted"]
    assert not decision.loc[0, "significant"]


def test_the_rule_needs_all_its_folds():
    results = fake_results(0, 0)
    del results[2022]
    with pytest.raises(ValueError, match="2022"):
        compare(results, CANDIDATES, AcceptanceRule())


@pytest.mark.parametrize("year", [2025, 2026])
def test_the_final_test_years_cannot_be_used(year):
    with pytest.raises(ValueError, match="final test"):
        run_fold(CANDIDATES, pd.Series(dtype=float), pd.DataFrame(), year)


def test_a_saved_run_is_never_overwritten(tmp_path):
    results = fake_results(10, 0)
    scores, tests, decision = decide(results)
    args = ("run1", {}, results, scores, tests, decision)
    kwargs = {"root": tmp_path / "git", "local_root": tmp_path / "local"}

    folder = save_run(*args, **kwargs)

    assert (folder / "verdicts.csv").exists()
    assert (tmp_path / "local" / "run1" / "fold_2021.parquet").exists()
    with pytest.raises(FileExistsError):
        save_run(*args, **kwargs)
