"""Yeo-Johnson power transform, written from the formula.

It makes a skewed column more symmetric. Unlike Box-Cox it also works with
zero and negative values. The best lambda is found by maximizing the
log-likelihood ourselves (grid search, then golden-section refinement).
"""
import math

import numpy as np


def yeo_johnson(x, lam):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    neg = ~pos
    if abs(lam) < 1e-9:
        out[pos] = np.log1p(x[pos])
    else:
        out[pos] = ((x[pos] + 1.0) ** lam - 1.0) / lam
    if abs(lam - 2.0) < 1e-9:
        out[neg] = -np.log1p(-x[neg])
    else:
        out[neg] = -(((-x[neg] + 1.0) ** (2.0 - lam)) - 1.0) / (2.0 - lam)
    return out


def yeo_johnson_inverse(y, lam):
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    pos = y >= 0
    neg = ~pos
    if abs(lam) < 1e-9:
        out[pos] = np.expm1(y[pos])
    else:
        out[pos] = np.power(np.maximum(y[pos] * lam + 1.0, 1e-12), 1.0 / lam) - 1.0
    if abs(lam - 2.0) < 1e-9:
        out[neg] = 1.0 - np.exp(-y[neg])
    else:
        base = np.maximum(-(2.0 - lam) * y[neg] + 1.0, 1e-12)
        out[neg] = 1.0 - np.power(base, 1.0 / (2.0 - lam))
    return out


def _log_likelihood(x, lam):
    y = yeo_johnson(x, lam)
    var = y.var()
    if not np.isfinite(var) or var <= 1e-300:
        return -np.inf
    n = len(x)
    jacobian = (lam - 1.0) * (np.sign(x) * np.log1p(np.abs(x))).sum()
    return -n / 2.0 * math.log(var) + jacobian


def find_lambda(x, low=-3.0, high=5.0):
    """Lambda that makes the transformed data look most like a normal curve."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or x.std() == 0:
        return 1.0  # lambda = 1 leaves the data unchanged
    grid = np.linspace(low, high, 65)
    scores = [_log_likelihood(x, lam) for lam in grid]
    best = int(np.argmax(scores))
    a = grid[max(best - 1, 0)]
    b = grid[min(best + 1, len(grid) - 1)]
    # golden-section search inside the best bracket
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = _log_likelihood(x, c), _log_likelihood(x, d)
    for _ in range(60):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _log_likelihood(x, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _log_likelihood(x, d)
        if abs(b - a) < 1e-6:
            break
    return (a + b) / 2.0


class YeoJohnson:
    """fit -> transform -> inverse, same pattern as the imputers."""

    def fit(self, x):
        self.lambda_ = find_lambda(x)
        return self

    def transform(self, x):
        return yeo_johnson(x, self.lambda_)

    def inverse(self, y):
        return yeo_johnson_inverse(y, self.lambda_)
