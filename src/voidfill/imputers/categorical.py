"""Imputers for categorical columns (text, bool, or numbers used as labels)."""
import numpy as np
import pandas as pd

from ..encoding import assign_values, count_values, observed_labels


class _CategoricalBase:
    """Shared fit/transform plumbing. Works on any column type."""

    def _check(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

    def fit(self, data):
        self._check(data)
        self.counts_ = {}
        for col in data.columns:
            ranked = count_values(observed_labels(data[col]))
            if not ranked:
                raise ValueError(f"Column '{col}' has no observed values")
            self.counts_[col] = ranked
        return self

    def fit_transform(self, data):
        return self.fit(data).transform(data)


class ModeImputer(_CategoricalBase):
    """Fills gaps with the most common label.

    Highest accuracy, but it inflates the biggest class. Ties go to the label
    that comes first alphabetically.
    """

    def fit(self, data):
        super().fit(data)
        self.fill_values_ = {c: ranked[0][0] for c, ranked in self.counts_.items()}
        return self

    def transform(self, data):
        self._check(data)
        out = data.copy()
        for col, value in self.fill_values_.items():
            gaps = out[col].isna().to_numpy()
            if gaps.any():
                assign_values(out, col, gaps, value)
        return out


class ProportionalImputer(_CategoricalBase):
    """Fills gaps so the class ratios stay the same as in the known data.

    exact=True  : gaps are shared out by the observed ratios (largest-remainder
                  rounding), so the ratios come out as close as whole numbers allow.
    exact=False : each gap is an independent random draw from the observed ratios.
    """

    def __init__(self, exact=True, random_state=None):
        self.exact = exact
        self.random_state = random_state

    def transform(self, data):
        self._check(data)
        out = data.copy()
        rng = np.random.default_rng(self.random_state)
        for col, ranked in self.counts_.items():
            gaps = out[col].isna().to_numpy()
            n_gaps = int(gaps.sum())
            if n_gaps == 0:
                continue
            labels = [label for label, _ in ranked]
            counts = np.array([c for _, c in ranked], dtype=float)
            probs = counts / counts.sum()
            if self.exact:
                raw = probs * n_gaps
                base = np.floor(raw).astype(int)
                leftover = n_gaps - base.sum()
                order = np.argsort(-(raw - base), kind="mergesort")
                base[order[:leftover]] += 1  # biggest remainders get the extra ones
                picks = np.repeat(np.arange(len(labels)), base)
                rng.shuffle(picks)
            else:
                picks = rng.choice(len(labels), size=n_gaps, p=probs)
            values = np.array(labels)
            if values.dtype.kind in "US":
                values = values.astype(object)
            assign_values(out, col, gaps, values[picks])
        return out
