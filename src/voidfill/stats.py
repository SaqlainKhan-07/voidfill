"""Statistics written from scratch with NumPy.

Nothing in here calls SciPy or scikit-learn. Every formula is written out so
it can be read, checked and explained. The tests compare these functions with
SciPy/pandas to prove the math is correct.
"""
import math

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def rankdata(x):
    """Ranks starting at 1. Tied values get the average of their ranks."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    # a new tie-group starts wherever the sorted value changes
    new_group = np.r_[True, sorted_x[1:] != sorted_x[:-1]]
    group_id = np.cumsum(new_group) - 1
    positions = np.arange(1, n + 1)
    avg_rank = np.bincount(group_id, weights=positions) / np.bincount(group_id)
    ranks = np.empty(n)
    ranks[order] = avg_rank[group_id]
    return ranks


def _numeric_pairs(x, y):
    """Keep only the rows where both values are present."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    return x[ok], y[ok]


def _category_codes(values):
    """Turn category labels into integers 0..k-1."""
    codes, _ = pd.factorize(np.asarray(values, dtype=object))
    return codes


# --------------------------------------------------------------------------
# Shape of one column
# --------------------------------------------------------------------------
def mean(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return x.sum() / len(x)


def std(x, ddof=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n - ddof <= 0:
        return 0.0
    m = x.sum() / n
    return math.sqrt(((x - m) ** 2).sum() / (n - ddof))


def skewness(x):
    """Fisher-Pearson skewness: mean((x-m)^3) / variance^1.5."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return 0.0
    d = x - x.mean()
    m2 = (d ** 2).mean()
    if m2 == 0:
        return 0.0
    return float((d ** 3).mean() / m2 ** 1.5)


def excess_kurtosis(x):
    """mean((x-m)^4) / variance^2 - 3 (a normal curve gives 0)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 4:
        return 0.0
    d = x - x.mean()
    m2 = (d ** 2).mean()
    if m2 == 0:
        return 0.0
    return float((d ** 4).mean() / m2 ** 2 - 3.0)


def jarque_bera(x):
    """Normality test. Returns (statistic, p_value).

    JB = n/6 * (skew^2 + kurtosis^2 / 4). For large n it follows a chi-square
    curve with 2 degrees of freedom, whose tail is simply exp(-JB/2).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 8:
        return 0.0, 1.0
    s = skewness(x)
    k = excess_kurtosis(x)
    jb = n / 6.0 * (s ** 2 + k ** 2 / 4.0)
    return jb, math.exp(-jb / 2.0)


# --------------------------------------------------------------------------
# Association between two columns (pairwise-complete)
# --------------------------------------------------------------------------
def pearson(x, y):
    x, y = _numeric_pairs(x, y)
    if len(x) < 3:
        return 0.0
    dx = x - x.mean()
    dy = y - y.mean()
    denom = math.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    if denom == 0:
        return 0.0
    return float((dx * dy).sum() / denom)


def spearman(x, y):
    """Spearman = Pearson computed on the ranks."""
    x, y = _numeric_pairs(x, y)
    if len(x) < 3:
        return 0.0
    return pearson(rankdata(x), rankdata(y))


def correlation_ratio(categories, values):
    """Association between a categorical and a numeric column (0 to 1).

    eta^2 = between-group variation / total variation. The raw value is
    biased upward for small samples, so we use the adjusted (epsilon^2) form.
    """
    cats = np.asarray(categories, dtype=object)
    vals = np.asarray(values, dtype=float)
    ok = ~(pd.isna(cats) | np.isnan(vals))
    cats, vals = cats[ok], vals[ok]
    n = len(vals)
    if n < 3:
        return 0.0
    codes = _category_codes(cats)
    k = int(codes.max()) + 1
    if k < 2 or k >= n:
        return 0.0
    grand = vals.mean()
    sst = ((vals - grand) ** 2).sum()
    if sst == 0:
        return 0.0
    counts = np.bincount(codes)
    group_means = np.bincount(codes, weights=vals) / counts
    ssb = (counts * (group_means - grand) ** 2).sum()
    eta2 = ssb / sst
    adjusted = 1.0 - (1.0 - eta2) * (n - 1) / (n - k)
    return math.sqrt(max(0.0, min(1.0, adjusted)))


def binned_eta(x, y, bins=8):
    """Catches non-linear links such as U-shapes that Pearson/Spearman miss.

    Cut x into equal-count bins, then ask how much of y's variation the bins
    explain (the correlation ratio above).
    """
    x, y = _numeric_pairs(x, y)
    n = len(x)
    if n < 20:
        return 0.0
    ranks = rankdata(x)
    bin_id = np.minimum(((ranks - 1) / n * bins).astype(int), bins - 1)
    return correlation_ratio(bin_id, y)


def cramers_v(a, b):
    """Association between two categorical columns (0 to 1), bias-corrected."""
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    ok = ~(pd.isna(a) | pd.isna(b))
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 3:
        return 0.0
    ca, cb = _category_codes(a), _category_codes(b)
    r, k = int(ca.max()) + 1, int(cb.max()) + 1
    if r < 2 or k < 2:
        return 0.0
    table = np.bincount(ca * k + cb, minlength=r * k).reshape(r, k).astype(float)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return float(min(1.0, math.sqrt(phi2_corr / denom)))


# --------------------------------------------------------------------------
# Special functions (needed to turn test statistics into p-values)
# --------------------------------------------------------------------------
_TINY = 1e-300


def _beta_continued_fraction(a, b, x, max_iter=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > _TINY else _TINY
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > _TINY else _TINY
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def gammaq(a, x, max_iter=1000, eps=3e-14):
    """Regularized upper incomplete gamma function Q(a, x)."""
    if x <= 0.0:
        return 1.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:  # series for P(a, x), then Q = 1 - P
        ap, total = a, 1.0 / a
        delta = total
        for _ in range(max_iter):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * eps:
                break
        return 1.0 - total * math.exp(log_front)
    b = x + 1.0 - a  # continued fraction for Q(a, x)
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, max_iter + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = d if abs(d) > _TINY else _TINY
        c = b + an / c
        c = c if abs(c) > _TINY else _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return math.exp(log_front) * h


def t_pvalue_two_sided(t, df):
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def chi2_pvalue(statistic, df):
    return gammaq(df / 2.0, statistic / 2.0)


# --------------------------------------------------------------------------
# Hypothesis tests used by the missingness diagnostics
# --------------------------------------------------------------------------
def welch_t_test(a, b):
    """Do two groups have different means? Returns (t, p_value)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0, 1.0
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se2 = va / na + vb / nb
    if se2 == 0:
        return 0.0, 1.0
    t = (a.mean() - b.mean()) / math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return float(t), float(t_pvalue_two_sided(t, df))


def chi2_independence(table):
    """Chi-square test of independence on a contingency table."""
    table = np.asarray(table, dtype=float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    r, k = table.shape
    if r < 2 or k < 2:
        return 0.0, 0, 1.0
    n = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    stat = ((table - expected) ** 2 / expected).sum()
    df = (r - 1) * (k - 1)
    return float(stat), df, float(chi2_pvalue(stat, df))


def chi2_flag_vs_categories(flag, categories):
    """Chi-square test: is a 0/1 flag related to a categorical column?"""
    cats = np.asarray(categories, dtype=object)
    flag = np.asarray(flag, dtype=int)
    ok = ~pd.isna(cats)
    cats, flag = cats[ok], flag[ok]
    if len(cats) == 0:
        return 0.0, 0, 1.0
    codes = _category_codes(cats)
    k = int(codes.max()) + 1
    table = np.bincount(codes * 2 + flag, minlength=k * 2).reshape(k, 2)
    return chi2_independence(table)


# --------------------------------------------------------------------------
# Distribution comparison (used by the scorer)
# --------------------------------------------------------------------------
def ks_statistic(a, b):
    """Largest gap between the two empirical distribution curves (0 to 1)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return 1.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(cdf_a - cdf_b).max())


def tv_distance(a, b):
    """Total-variation distance between two lists of category labels."""
    def proportions(values):
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        total = sum(counts.values())
        return {k: c / total for k, c in counts.items()}

    if len(a) == 0 or len(b) == 0:
        return 1.0
    pa, pb = proportions(a), proportions(b)
    keys = set(pa) | set(pb)
    return 0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in keys)
