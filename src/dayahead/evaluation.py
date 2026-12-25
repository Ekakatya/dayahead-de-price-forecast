"""Is a saved model version better than the benchmarks and than the best version so far?

The rules are fixed here, before a new version is run, and apply to every version alike.
Versions are judged in registry order: an accepted version becomes the champion that the next
one has to beat. A rejected version stays in the history.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

BENCHMARK_PREFIXES = ("naive", "seasonal_naive", "lear")
COVER_LIMITS = {"cover50": (0.47, 0.53), "cover90": (0.87, 0.93)}
MAX_RMSE_GROWTH = 0.03      # above this a warning, not a rejection


def check_version(score: pd.DataFrame, model: str, champion: pd.Series | None = None):
    """Judge one run.

    score: the score.csv of the version (rows: models). champion: the score row of the best
    accepted version, or None. Returns (accepted, list of (status, text)).
    """
    new = score.loc[model]
    checks = []

    def add(ok, text, failed="FAIL"):
        checks.append(("PASS" if ok else failed, text))

    if pd.isna(new.get("pinball")):
        add(False, "no quantile forecast, pinball cannot be computed")
    for name, row in score.iterrows():
        if not name.startswith(BENCHMARK_PREFIXES):
            continue
        for metric in ("MAE", "pinball"):
            if pd.notna(row.get(metric)):
                add(new[metric] < row[metric],
                    f"beats {name} on {metric}: {new[metric]:.3f} vs {row[metric]:.3f}")

    if champion is not None:
        add(new["pinball"] < champion["pinball"],
            f"pinball below champion: {new['pinball']:.3f} vs {champion['pinball']:.3f}")
        add(new["MAE"] <= champion["MAE"],
            f"MAE not above champion: {new['MAE']:.3f} vs {champion['MAE']:.3f}")
        for metric, (low, high) in COVER_LIMITS.items():
            add(low <= new[metric] <= high, f"{metric} {new[metric]:.3f} in [{low}, {high}]")
        growth = new["RMSE"] / champion["RMSE"] - 1
        add(growth <= MAX_RMSE_GROWTH, f"RMSE change {growth:+.1%}", failed="WARN")

    return all(status != "FAIL" for status, _ in checks), checks


def pinball_by_day(actual: pd.Series, quantiles: pd.DataFrame) -> pd.Series:
    """Mean pinball loss of every local day."""
    losses = []
    for tau in quantiles.columns:
        diff = actual - quantiles[tau]
        losses.append(np.maximum(tau * diff, (tau - 1) * diff))
    hourly = sum(losses) / len(losses)
    return hourly.groupby(hourly.index.tz_convert("Europe/Berlin").date).mean()


def diebold_mariano(new_loss: pd.Series, old_loss: pd.Series, max_lag: int = 7) -> float:
    """One-sided p-value of "the new model has the lower expected daily loss".

    Newey-West variance, because the losses of neighbouring days are correlated.
    """
    d = (old_loss - new_loss).dropna().to_numpy()
    n = len(d)
    centred = d - d.mean()
    variance = centred @ centred / n
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1 - lag / (max_lag + 1)
        variance += 2 * weight * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return float("nan")
    return float(norm.sf(d.mean() / np.sqrt(variance / n)))
