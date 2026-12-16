import numpy as np
import pandas as pd

from voidfill.missingness import diagnose_missingness, missingness_probabilities
from voidfill.profiler import association, profile_columns, rank_predictors

rng = np.random.default_rng(2)
N = 1500


def test_profile_basics():
    df = pd.DataFrame({"a": rng.normal(size=N), "b": rng.lognormal(size=N),
                       "c": rng.choice(["u", "v"], size=N).astype(object)})
    df.loc[:149, "a"] = np.nan
    p = profile_columns(df, {"a": "numeric", "b": "numeric", "c": "categorical"})
    assert p["a"].n_missing == 150 and np.isclose(p["a"].pct_missing, 0.1)
    assert p["a"].normal is True and p["b"].normal is False
    assert p["b"].skew > 1 and p["c"].n_unique == 2


def test_association_finds_linear_nonlinear_and_nothing():
    x = rng.normal(size=N)
    assert association(x, "numeric", 2 * x + rng.normal(size=N), "numeric")[0] > 0.7
    s, curved = association(x, "numeric", x ** 2 + 0.1 * rng.normal(size=N), "numeric")
    assert s > 0.7 and curved
    assert association(x, "numeric", rng.normal(size=N), "numeric")[0] < 0.2


def test_rank_predictors_puts_related_columns_first():
    x = rng.normal(size=N)
    df = pd.DataFrame({"t": x + 0.3 * rng.normal(size=N), "x": x, "noise": rng.normal(size=N)})
    kinds = {c: "numeric" for c in df}
    ranked = rank_predictors(df, kinds, profile_columns(df, kinds), "t")
    assert ranked[0][0] == "x" and ranked[0][1] > 0.8


def test_missingness_detects_dependence_and_stays_quiet_for_mcar():
    x = rng.normal(size=N)
    other = rng.normal(size=N)
    mar = pd.DataFrame({"x": x, "other": other, "t": rng.normal(size=N)})
    mar.loc[rng.random(N) < 1 / (1 + np.exp(-3 * x)), "t"] = np.nan   # depends on x
    kinds = {c: "numeric" for c in mar}
    info = diagnose_missingness(mar, kinds)["t"]
    assert info.tested and [c for c, _ in info.depends_on] == ["x"]
    assert "MNAR" in info.verdict
    mcar = mar.copy()
    mcar["t"] = rng.normal(size=N)
    mcar.loc[rng.random(N) < 0.2, "t"] = np.nan
    assert diagnose_missingness(mcar, kinds)["t"].depends_on == []


def test_missingness_probabilities_are_higher_where_gaps_are_likely():
    x = rng.normal(size=N)
    df = pd.DataFrame({"x": x, "t": rng.normal(size=N)})
    df.loc[rng.random(N) < 1 / (1 + np.exp(-3 * x)), "t"] = np.nan
    p = missingness_probabilities(df, "t", [("x", 0.0)])
    assert p[x > 1].mean() > p[x < -1].mean() + 0.3
