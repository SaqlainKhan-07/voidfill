import math

import numpy as np

from ..encoding import DesignEncoder, to_float
from .targeted import TargetedImputer


class LinearRegressionImputer(TargetedImputer):
    """Fills a numeric column from a straight-line fit to the other columns.

    Least squares through the normal equations:  beta = (A'A + ridge*I)^-1 A'y
    noise=True  -> adds a random residual  e ~ N(0, sigma^2)  to every filled
                   value (stochastic regression), so the column keeps its
                   natural spread instead of collapsing onto the line.
    """

    def __init__(self, target=None, predictors=None, noise=True, ridge=1e-6,
                 clip=True, random_state=None):
        super().__init__(target, predictors, random_state)
        self.noise = noise
        self.ridge = ridge
        self.clip = clip

    def _fit_target(self, data, target, predictors):
        encoder = DesignEncoder(scale=True).fit(data, predictors)
        X = encoder.transform(data)
        y = to_float(data[target])
        seen = ~np.isnan(y)
        X, y = X[seen], y[seen]
        n, p = X.shape
        if n < p + 3:
            raise ValueError(f"Not enough observed rows to fit a regression for '{target}'")
        A = np.hstack([np.ones((n, 1)), X])
        penalty = self.ridge * np.eye(p + 1)
        penalty[0, 0] = 0.0  # never shrink the intercept
        beta = np.linalg.solve(A.T @ A + penalty, A.T @ y)
        resid = y - A @ beta
        sigma = math.sqrt((resid ** 2).sum() / max(n - p - 1, 1))
        spread = y.var()
        r2 = 1.0 - resid.var() / spread if spread > 0 else 0.0
        return {"encoder": encoder, "beta": beta, "sigma": sigma, "r2": r2,
                "low": float(y.min()), "high": float(y.max())}

    def _predict_target(self, data, target, model, gaps):
        X = model["encoder"].transform(data)[gaps]
        pred = model["beta"][0] + X @ model["beta"][1:]
        if self.noise:
            pred = pred + self._rng().normal(0.0, model["sigma"], size=len(pred))
        if self.clip:
            pred = np.clip(pred, model["low"], model["high"])
        return pred


class KernelRegressionImputer(TargetedImputer):
    """Non-linear fill: a weighted average of similar rows (Nadaraya-Watson).

    Every known row votes with weight  exp(-d^2 / (2 h^2))  where d is its
    distance to the row being filled (numeric predictors, standardized).
    Close rows count a lot, far rows almost nothing, so curves, bends and
    U-shapes are followed without us assuming a formula.
    """

    def __init__(self, target=None, predictors=None, noise=True, bandwidth=None,
                 max_donors=2000, random_state=None):
        super().__init__(target, predictors, random_state)
        self.noise = noise
        self.bandwidth = bandwidth
        self.max_donors = max_donors

    @staticmethod
    def _smooth(queries, donors, donor_y, h, skip_self=False):
        """Weighted average of donor_y for each query row (processed in chunks)."""
        out = np.empty(len(queries))
        chunk = max(1, int(2_000_000 // max(len(donors), 1)))
        for start in range(0, len(queries), chunk):
            q = queries[start:start + chunk]
            d2 = ((q[:, None, :] - donors[None, :, :]) ** 2).sum(axis=2)
            log_w = -d2 / (2.0 * h * h)
            if skip_self:
                rows = np.arange(len(q))
                log_w[rows, start + rows] = -np.inf
            log_w -= log_w.max(axis=1, keepdims=True)  # avoids underflow
            w = np.exp(log_w)
            out[start:start + chunk] = (w * donor_y).sum(axis=1) / w.sum(axis=1)
        return out

    def _fit_target(self, data, target, predictors):
        encoder = DesignEncoder(scale=True, numeric_only=True).fit(data, predictors)
        if encoder.n_features_ == 0:
            raise ValueError("Kernel regression needs at least one numeric predictor")
        X = encoder.transform(data)
        y = to_float(data[target])
        seen = np.where(~np.isnan(y))[0]
        if len(seen) < 10:
            raise ValueError("Not enough observed rows for kernel regression")
        if len(seen) > self.max_donors:
            seen = np.sort(self._rng().choice(seen, size=self.max_donors, replace=False))
        donors, donor_y = X[seen], y[seen]
        d = donors.shape[1]
        n = len(donors)
        h = self.bandwidth
        if h is None:  # Silverman's rule of thumb, in standardized units
            h = (4.0 / (d + 2.0)) ** (1.0 / (d + 4.0)) * n ** (-1.0 / (d + 4.0))
        # leave-one-out residuals tell us how noisy the real data is around the curve
        loo = self._smooth(donors, donors, donor_y, h, skip_self=True)
        sigma = float(np.sqrt(np.mean((donor_y - loo) ** 2)))
        return {"encoder": encoder, "donors": donors, "y": donor_y, "h": h,
                "sigma": sigma, "low": float(donor_y.min()), "high": float(donor_y.max())}

    def _predict_target(self, data, target, model, gaps):
        X = model["encoder"].transform(data)[gaps]
        pred = self._smooth(X, model["donors"], model["y"], model["h"])
        if self.noise:
            pred = pred + self._rng().normal(0.0, model["sigma"], size=len(pred))
        return np.clip(pred, model["low"], model["high"])
