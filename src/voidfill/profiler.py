"""Step 2 and 3 of the pipeline: describe each column and find related columns."""
from dataclasses import dataclass

import numpy as np

from .encoding import to_float, to_object
from .stats import (binned_eta, correlation_ratio, cramers_v, excess_kurtosis,
                    jarque_bera, pearson, skewness, spearman)


@dataclass
class ColumnProfile:
    name: str
    kind: str                    # "numeric" or "categorical"
    n_rows: int
    n_missing: int
    pct_missing: float
    n_unique: int
    skew: float = 0.0
    excess_kurtosis: float = 0.0
    normal: bool = None          # None for categorical columns
    is_constant: bool = False
    is_ordinal: bool = False


def profile_columns(frame, kinds, ordinal=()):
    profiles = {}
    for col, kind in kinds.items():
        series = frame[col]
        n = len(series)
        missing = int(series.isna().sum())
        if kind == "numeric":
            x = to_float(series)
            known = x[~np.isnan(x)]
            n_unique = len(np.unique(known))
            p = ColumnProfile(col, kind, n, missing, missing / n if n else 0.0, n_unique,
                              is_ordinal=col in ordinal)
            if len(known) >= 3:
                p.skew = skewness(known)
                p.excess_kurtosis = excess_kurtosis(known)
                if len(known) >= 8:
                    p.normal = bool(jarque_bera(known)[1] > 0.05)
            p.is_constant = n_unique <= 1
        else:
            arr = to_object(series)
            known = arr[~series.isna().to_numpy()]
            n_unique = len(set(known.tolist()))
            p = ColumnProfile(col, kind, n, missing, missing / n if n else 0.0, n_unique,
                              is_constant=n_unique <= 1)
        profiles[col] = p
    return profiles


def association(a, kind_a, b, kind_b):
    """How strongly are two columns related? Returns (strength 0-1, is_nonlinear).

    numeric  vs numeric     : max of |Pearson|, |Spearman| and binned eta (the last
                              one also sees U-shapes). If the binned eta beats the
                              linear measures by a clear margin, we flag "non-linear".
    categorical vs categorical : Cramer's V
    categorical vs numeric  : correlation ratio (eta)
    """
    if kind_a == "numeric" and kind_b == "numeric":
        linear = max(abs(pearson(a, b)), abs(spearman(a, b)))
        curved = max(binned_eta(a, b), binned_eta(b, a))
        strength = max(linear, curved)
        return strength, bool(curved - linear > 0.15)
    if kind_a == "categorical" and kind_b == "categorical":
        return cramers_v(a, b), False
    if kind_a == "categorical":
        return correlation_ratio(a, b), False
    return correlation_ratio(b, a), False


def rank_predictors(frame, kinds, profiles, target, max_missing=0.5):
    """All other usable columns ranked by association with the target.

    Returns a list of (column, strength, nonlinear), strongest first.
    """
    def values(col):
        return to_float(frame[col]) if kinds[col] == "numeric" else to_object(frame[col])

    t_values = values(target)
    ranked = []
    for col in kinds:
        if col == target:
            continue
        prof = profiles[col]
        if prof.is_constant or prof.pct_missing > max_missing:
            continue
        strength, curved = association(t_values, kinds[target], values(col), kinds[col])
        ranked.append((col, float(strength), curved))
    ranked.sort(key=lambda r: -r[1])
    return ranked
