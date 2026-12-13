"""Forecast accuracy metrics. Inputs are array-likes of equal length without NaN
(the backtest drops incomplete hours before scoring)."""

import numpy as np


def _arrays(*args):
    return tuple(np.asarray(a, dtype=float) for a in args)


def mae(y, f) -> float:
    """Mean absolute error."""
    y, f = _arrays(y, f)
    return float(np.mean(np.abs(f - y)))


def rmse(y, f) -> float:
    """Root mean squared error."""
    y, f = _arrays(y, f)
    return float(np.sqrt(np.mean((f - y) ** 2)))


def me(y, f) -> float:
    """Mean error (bias): forecast minus actual. Positive = forecast too high on average."""
    y, f = _arrays(y, f)
    return float(np.mean(f - y))


def rmae(y, f, f_ref) -> float:
    """Model MAE relative to a reference forecast (naive). Below 1 = better than reference."""
    return mae(y, f) / mae(y, f_ref)


def pinball_loss(y, q_pred, tau: float) -> float:
    """Pinball (quantile) loss of the tau-quantile forecast, averaged over observations."""
    y, q = _arrays(y, q_pred)
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def coverage(y, lower, upper) -> float:
    """Share of observations inside the interval [lower, upper]."""
    y, lower, upper = _arrays(y, lower, upper)
    return float(np.mean((y >= lower) & (y <= upper)))


def interval_width(lower, upper) -> float:
    """Mean width of the interval."""
    lower, upper = _arrays(lower, upper)
    return float(np.mean(upper - lower))


def mean_pinball(y, quantiles) -> float:
    """Pinball loss averaged over all quantile levels.

    `quantiles` is a DataFrame whose columns are the levels (0.05 ... 0.95).
    """
    return float(np.mean([pinball_loss(y, quantiles[tau], tau) for tau in quantiles.columns]))
