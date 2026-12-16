import numpy as np

from ..encoding import assign_values
from ..stats import std
from ..transforms import YeoJohnson
from .base import BaseImputer
from .simple import get_known_values


class YeoJohnsonImputer(BaseImputer):
    """For skewed columns: transform, fill in the transformed space, transform back.

    center="mean"/"median": the constant used in the transformed space.
    stochastic=True: draw from a normal curve in the transformed space instead
    (keeps the skewed shape of the column after back-transforming).
    Note: a mean in transformed space comes back as something between the
    median and the mean of the original column.
    """

    def __init__(self, center="mean", stochastic=False, random_state=None):
        self.center = center
        self.stochastic = stochastic
        self.random_state = random_state

    def fit(self, data):
        self._check(data)
        self.params_ = {}
        for col in data.columns:
            known = get_known_values(data[col].to_numpy(dtype=float, na_value=np.nan))
            yj = YeoJohnson().fit(known)
            z = yj.transform(known)
            middle = float(np.median(z)) if self.center == "median" else float(z.mean())
            self.params_[col] = (yj, middle, std(z), float(z.min()), float(z.max()))
        return self

    def transform(self, data):
        self._check(data)
        out = data.copy()
        rng = np.random.default_rng(self.random_state)
        for col, (yj, middle, spread, low, high) in self.params_.items():
            gaps = out[col].isna().to_numpy()
            n_gaps = int(gaps.sum())
            if n_gaps == 0:
                continue
            if self.stochastic:
                z = np.clip(rng.normal(middle, spread, size=n_gaps), low, high)
            else:
                z = np.full(n_gaps, middle)
            assign_values(out, col, gaps, yj.inverse(z))
        return out
