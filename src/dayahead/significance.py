"""Is one model really better than another? Tests on DAILY average losses.

The 24 hourly forecasts of a day are issued together and their errors are strongly related, so
one local day is one observation (the multivariate Diebold-Mariano test of Lago et al., 2021).
In every function a NEGATIVE difference means the model is better than the reference.
"""

import numpy as np
import pandas as pd
from scipy import stats

from dayahead.config import LOCAL_TZ

LOSSES = ("pinball", "mae")


def daily_loss(actual: pd.Series, quantiles: pd.DataFrame, loss: str = "pinball") -> pd.Series:
    """Mean loss of every local day: pinball over all quantile levels, or MAE of the median."""
    y = actual.to_numpy(dtype=float)
    if loss == "pinball":
        levels = np.asarray(quantiles.columns, dtype=float)
        diff = y[:, None] - quantiles.to_numpy(dtype=float)
        hourly = np.maximum(levels * diff, (levels - 1) * diff).mean(axis=1)
    elif loss == "mae":
        hourly = np.abs(y - quantiles[0.5].to_numpy(dtype=float))
    else:
        raise ValueError(f"unknown loss {loss!r}, expected one of {LOSSES}")
    day = actual.index.tz_convert(LOCAL_TZ).date
    return pd.Series(hourly, index=actual.index).groupby(day).mean()


def diebold_mariano(difference, lags: int = 7) -> tuple[float, float]:
    """Two-sided DM test of "the mean daily loss difference is zero": (statistic, p-value).

    The variance is Newey-West with `lags` days, because good and bad days come in runs. The
    statistic has the Harvey-Leybourne-Newbold correction and is compared with Student's t.
    """
    d = np.asarray(difference, dtype=float)
    n = len(d)
    if n <= lags + 1:
        return np.nan, np.nan
    centred = d - d.mean()
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    statistic = d.mean() / np.sqrt(variance / n)
    horizon = 1     # one step ahead in units of days
    statistic *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))


def bootstrap_ci(
    difference, block_days: int = 7, n_boot: int = 5000, level: float = 0.95, seed: int = 42
) -> tuple[float, float]:
    """Confidence interval of the mean daily difference: moving block bootstrap over days.

    Whole blocks of consecutive days are drawn, so the dependence between neighbouring days is
    kept (drawing single days would give intervals that are too narrow).
    """
    d = np.asarray(difference, dtype=float)
    n = len(d)
    if n < block_days:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    starts = rng.integers(0, n - block_days + 1, size=(n_boot, n_blocks))
    index = (starts[:, :, None] + np.arange(block_days)).reshape(n_boot, -1)[:, :n]
    means = d[index].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def holm(p_values) -> np.ndarray:
    """Holm correction: adjusted p-values for several comparisons made at once."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted
