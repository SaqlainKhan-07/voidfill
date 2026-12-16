import numpy as np
import pandas as pd
import pytest

from voidfill.imputers import (KernelRegressionImputer, KNNImputer, LinearRegressionImputer,
                               MeanImputer, NaiveBayesImputer, YeoJohnsonImputer)

rng = np.random.default_rng(1)
N = 800
X = rng.normal(size=N)
Z = rng.normal(size=N)
DF = pd.DataFrame({
    "x": X, "z": Z,
    "y": 2 * X + 0.5 * rng.normal(size=N),
    "q": X ** 2 + 0.2 * rng.normal(size=N),
    "cat": np.where(X > 0, "pos", "neg").astype(object),
})


def hide(col, frac=0.2, seed=5):
    r = np.random.default_rng(seed)
    gaps = r.random(N) < frac
    d = DF.copy()
    d.loc[gaps, col] = np.nan
    return d, gaps


def rmse(out, gaps, col):
    return float(np.sqrt(((out.loc[gaps, col] - DF.loc[gaps, col]) ** 2).mean()))


def test_linear_regression_recovers_the_line():
    d, gaps = hide("y")
    out = LinearRegressionImputer("y", noise=False).fit_transform(d)
    assert rmse(out, gaps, "y") < 0.6
    assert rmse(out, gaps, "y") < rmse(MeanImputer().fit_transform(d[["y"]]), gaps, "y") / 3


def test_noise_keeps_the_spread():
    d, gaps = hide("y", 0.4)
    plain = LinearRegressionImputer("y", noise=False).fit_transform(d)["y"].std()
    noisy = LinearRegressionImputer("y", noise=True, random_state=0).fit_transform(d)["y"].std()
    assert abs(noisy - DF["y"].std()) < abs(plain - DF["y"].std())


def test_kernel_regression_follows_a_curve_that_a_line_cannot():
    d, gaps = hide("q")
    curve = KernelRegressionImputer("q", ["x"], noise=False).fit_transform(d)
    line = LinearRegressionImputer("q", ["x"], noise=False).fit_transform(d)
    assert rmse(curve, gaps, "q") < 0.5 * rmse(line, gaps, "q")


def test_knn_numeric_and_categorical():
    d, gaps = hide("y")
    out = KNNImputer("y", ["x", "z"], k=7).fit_transform(d)
    assert rmse(out, gaps, "y") < 1.0
    d, gaps = hide("cat")
    out = KNNImputer("cat", ["x", "z"]).fit_transform(d)
    assert (out.loc[gaps, "cat"] == DF.loc[gaps, "cat"]).mean() > 0.9


def test_knn_handles_missing_predictors():
    d, gaps = hide("y")
    d.loc[::11, "x"] = np.nan
    out = KNNImputer("y", ["x", "z"]).fit_transform(d)
    assert out["y"].isna().sum() == 0


def test_naive_bayes_predicts_the_class():
    d, gaps = hide("cat")
    out = NaiveBayesImputer("cat", ["x", "z"]).fit_transform(d)
    assert (out.loc[gaps, "cat"] == DF.loc[gaps, "cat"]).mean() > 0.9


def test_targeted_imputers_fill_all_columns_when_no_target_given():
    d = DF[["x", "z", "y"]].copy()
    d.loc[::9, "y"] = np.nan
    d.loc[::13, "z"] = np.nan
    out = LinearRegressionImputer().fit_transform(d)
    assert out.isna().sum().sum() == 0


def test_wrong_target_type_is_rejected():
    with pytest.raises(TypeError):
        LinearRegressionImputer("cat").fit(DF)
    with pytest.raises(TypeError):
        NaiveBayesImputer("x").fit(DF)


def test_train_test_no_leakage():
    train, _ = hide("y")
    test = DF.iloc[:20].copy()
    test.loc[test.index[:5], "y"] = np.nan
    imp = LinearRegressionImputer("y", noise=False).fit(train)
    out = imp.transform(test)
    assert out["y"].isna().sum() == 0
    assert np.allclose(out["y"][5:], test["y"][5:])


def test_yeo_johnson_imputer_on_skewed_column():
    sk = pd.DataFrame({"a": rng.lognormal(0, 1, 600)})
    sk.loc[:119, "a"] = np.nan
    out = YeoJohnsonImputer().fit_transform(sk)
    assert out["a"].isna().sum() == 0
    assert out["a"].iloc[0] > 0
    stoch = YeoJohnsonImputer(stochastic=True, random_state=0).fit_transform(sk)
    assert stoch["a"].iloc[:120].nunique() > 50
