import numpy as np
import pandas as pd
import pytest

from voidfill import stats, transforms

rng = np.random.default_rng(0)
A = rng.normal(size=300)
B = 0.5 * A + rng.normal(size=300)


def test_pearson_spearman_match_pandas():
    s = pd.Series(A)
    assert np.isclose(stats.pearson(A, B), s.corr(pd.Series(B)))
    ranked = s.rank().corr(pd.Series(B).rank())  # Spearman = Pearson on ranks
    assert np.isclose(stats.spearman(A, B), ranked)


def test_pairwise_complete_ignores_nan():
    x = np.array([1.0, 2, 3, 4, np.nan, 6])
    y = np.array([2.0, 4, 6, 8, 10, np.nan])
    assert np.isclose(stats.pearson(x, y), 1.0)


def test_skew_and_kurtosis():
    x = rng.lognormal(size=500)
    assert np.isclose(stats.skewness(x), pd.Series(x).skew(), atol=0.05)
    assert stats.skewness(x) > 1


def test_rankdata_ties():
    assert list(stats.rankdata([10, 20, 20, 30])) == [1.0, 2.5, 2.5, 4.0]


def test_welch_and_pvalues_match_scipy():
    sp = pytest.importorskip("scipy.stats")
    t, p = stats.welch_t_test(A, B + 0.3)
    ref = sp.ttest_ind(A, B + 0.3, equal_var=False)
    assert np.isclose(p, ref.pvalue)
    assert np.isclose(stats.chi2_pvalue(7.3, 3), sp.chi2.sf(7.3, 3))
    table = np.array([[20, 15], [10, 30]])
    stat, df, p = stats.chi2_independence(table)
    ref = sp.chi2_contingency(table, correction=False)
    assert np.isclose(stat, ref[0]) and np.isclose(p, ref[1])


def test_cramers_v_and_eta():
    x = rng.normal(size=400)
    cat = np.where(x > 0, "pos", "neg").astype(object)
    other = rng.choice(["a", "b"], size=400).astype(object)
    assert stats.cramers_v(cat, cat) > 0.9
    assert stats.cramers_v(cat, other) < 0.2
    assert stats.correlation_ratio(cat, x) > 0.7


def test_binned_eta_sees_u_shape_that_pearson_misses():
    x = rng.normal(size=600)
    y = x ** 2 + 0.1 * rng.normal(size=600)
    assert abs(stats.pearson(x, y)) < 0.2
    assert stats.binned_eta(x, y) > 0.7


def test_ks_and_tv():
    a = rng.normal(size=500)
    assert stats.ks_statistic(a, a) == 0
    assert stats.ks_statistic(a, a + 5) > 0.9
    assert stats.tv_distance(["a", "a", "b"], ["a", "a", "b"]) == 0
    assert stats.tv_distance(["a"], ["b"]) == 1


def test_jarque_bera_separates_normal_from_skewed():
    assert stats.jarque_bera(rng.normal(size=1000))[1] > 0.01
    assert stats.jarque_bera(rng.lognormal(size=1000))[1] < 0.001


def test_yeo_johnson_round_trip_and_lambda():
    x = np.concatenate([rng.lognormal(size=300), -rng.lognormal(size=50)])
    for lam in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0):
        assert np.allclose(transforms.yeo_johnson_inverse(transforms.yeo_johnson(x, lam), lam), x)
    skewed = rng.lognormal(size=500)
    yj = transforms.YeoJohnson().fit(skewed)
    assert abs(stats.skewness(yj.transform(skewed))) < abs(stats.skewness(skewed))
    sk = pytest.importorskip("sklearn.preprocessing")
    ref = sk.PowerTransformer(method="yeo-johnson", standardize=False).fit(skewed.reshape(-1, 1))
    assert np.isclose(yj.lambda_, ref.lambdas_[0], atol=1e-3)
