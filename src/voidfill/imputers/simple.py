import numpy as np
from .base import BaseImputer


def get_known_values(values):
    """Return only the values that are not missing."""
    known = values[~np.isnan(values)]
    if len(known) == 0:
        raise ValueError("Column has no observed values")
    return known


class MeanImputer(BaseImputer):
    """Fills gaps with the average of the known values."""

    def _compute(self, values):
        known = get_known_values(values)
        return known.sum() / len(known)  # mean = total / count


class MedianImputer(BaseImputer):
    """Fills gaps with the middle value of the known values."""

    def _compute(self, values):
        known = np.sort(get_known_values(values))
        n = len(known)
        middle = n // 2

        if n % 2 == 1:
            return known[middle]  # odd count: take the middle one
        return (known[middle - 1] + known[middle]) / 2  # even: average the two middle ones


class RandomSampleImputer(BaseImputer):
    """Fills each gap with a random pick from the known values.

    Unlike mean/median, this keeps the spread (variance) of the column.
    """

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, data):
        self._check(data)
        # Store the known values of each column to pick from later
        self.known_values_ = {}
        for col in data.columns:
            values = data[col].to_numpy(dtype=float)
            self.known_values_[col] = get_known_values(values)
        return self

    def transform(self, data):
        self._check(data)
        data = data.copy()
        rng = np.random.default_rng(self.random_state)
        for col, known in self.known_values_.items():
            gaps = data[col].isna().to_numpy()
            n_gaps = gaps.sum()
            if n_gaps > 0:
                data.loc[gaps, col] = rng.choice(known, size=n_gaps)
        return data
