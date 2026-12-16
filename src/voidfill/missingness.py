"""Step 4: does the pattern of gaps depend on the other columns?

What we CAN test: whether "this cell is missing" is related to the OBSERVED
values of other columns. If it is, the data is not MCAR (it looks MAR-like).
What we CANNOT test: whether missingness depends on the missing values
themselves (MNAR). The data simply doesn't contain that information, so we
never claim to rule it out.
"""
from dataclasses import dataclass, field

import numpy as np

from .encoding import DesignEncoder, to_float, to_object
from .stats import chi2_flag_vs_categories, welch_t_test

MNAR_NOTE = ("MNAR (missingness depending on the missing values themselves) "
             "cannot be tested from the data alone.")


@dataclass
class MissingnessInfo:
    column: str
    n_missing: int
    tested: bool
    depends_on: list = field(default_factory=list)   # [(other_column, adjusted_p)]
    verdict: str = ""


def diagnose_missingness(frame, kinds, alpha=0.05, min_group=5):
    """Compare each column's missing-flag against every other column."""
    results = {}
    n = len(frame)
    for target in kinds:
        flag = frame[target].isna().to_numpy()
        n_missing = int(flag.sum())
        if n_missing == 0:
            continue
        if n_missing < min_group or n - n_missing < min_group:
            results[target] = MissingnessInfo(
                target, n_missing, False, [],
                f"not tested (too few missing or observed cells). {MNAR_NOTE}")
            continue
        p_values = []
        for other, kind in kinds.items():
            if other == target:
                continue
            if kind == "numeric":
                x = to_float(frame[other])
                a, b = x[flag], x[~flag]
                if (~np.isnan(a)).sum() < min_group or (~np.isnan(b)).sum() < min_group:
                    continue
                p = welch_t_test(a, b)[1]
            else:
                p = chi2_flag_vs_categories(flag.astype(int), to_object(frame[other]))[2]
            p_values.append((other, p))
        n_tests = max(len(p_values), 1)
        hits = sorted(((c, min(1.0, p * n_tests)) for c, p in p_values if p * n_tests < alpha),
                      key=lambda r: r[1])  # Bonferroni correction
        if hits:
            names = ", ".join(c for c, _ in hits)
            verdict = (f"gaps are related to: {names} (not MCAR, looks MAR-like). {MNAR_NOTE}")
        else:
            verdict = f"no evidence that gaps depend on other columns. {MNAR_NOTE}"
        results[target] = MissingnessInfo(target, n_missing, True, hits, verdict)
    return results


def logistic_fit(X, y, l2=1e-2, n_iter=30):
    """Logistic regression by Newton's method (IRLS), written out in NumPy."""
    n, p = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(p + 1)
    ridge = l2 * np.eye(p + 1)
    ridge[0, 0] = 0.0
    for _ in range(n_iter):
        z = np.clip(A @ w, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-z))
        weight = mu * (1.0 - mu) + 1e-9
        grad = A.T @ (y - mu) - ridge @ w
        hess = (A.T * weight) @ A + ridge
        step = np.linalg.solve(hess, grad)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return w


def missingness_probabilities(frame, column, depends_on):
    """P(cell is missing) for every row, from the columns it depends on.

    Used so the scorer can hide values in the same kind of rows where real gaps occur.
    """
    cols = [c for c, _ in depends_on]
    flag = frame[column].isna().to_numpy().astype(float)
    encoder = DesignEncoder(scale=True).fit(frame, cols)
    X = encoder.transform(frame)
    if X.shape[1] == 0:
        return np.full(len(frame), flag.mean())
    w = logistic_fit(X, flag)
    z = np.clip(w[0] + X @ w[1:], -30, 30)
    return 1.0 / (1.0 + np.exp(-z))
