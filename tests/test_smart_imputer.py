import numpy as np
import pandas as pd
import pytest

from voidfill import SmartImputer

N = 1000


def make(seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=N)
    df = pd.DataFrame({
        "x": x,
        "y": 3 * x + 0.4 * r.normal(size=N),          # linear in x
        "w": r.normal(size=N),                         # unrelated, normal
        "sk": r.lognormal(0, 1, N),                    # unrelated, skewed
        "grp": np.where(x > 0, "A", "B").astype(object),
        "ind": r.choice(["u", "v", "w"], size=N, p=[.6, .3, .1]).astype(object),
        "size": r.choice(["S", "M", "L"], size=N).astype(object),
    })
    d = df.copy()
    for col, frac in [("y", .15), ("w", .15), ("sk", .15), ("grp", .1), ("ind", .2), ("size", .1)]:
        d.loc[r.random(N) < frac, col] = np.nan
    return df, d


def test_fills_everything_and_does_not_touch_input():
    truth, d = make()
    before = d.copy()
    out = SmartImputer(random_state=0, ordinal_columns={"size": ["S", "M", "L"]}).fit_transform(d)
    assert out.isna().sum().sum() == 0
    assert d.equals(before)
    assert list(out.columns) == list(d.columns)
    observed = d["grp"].notna()
    assert (out.loc[observed, "grp"] == d.loc[observed, "grp"]).all()


def test_picks_sensible_methods():
    _, d = make()
    imp = SmartImputer(random_state=0).fit(d)
    chosen = {c: r.chosen for c, r in imp.report_.columns.items()}
    assert chosen["y"] in ("linear_regression", "knn", "kernel_regression")
    assert chosen["w"] in ("mean", "median", "random_sample")
    assert chosen["grp"] in ("knn", "naive_bayes")
    assert chosen["ind"] in ("mode", "proportional")
    assert "x" in imp.report_.columns["y"].predictors


def test_beats_mean_on_a_related_column():
    truth, d = make()
    gaps = d["y"].isna()
    out = SmartImputer(random_state=0, preserve_distribution=False).fit_transform(d)
    smart = np.sqrt(((out.loc[gaps, "y"] - truth.loc[gaps, "y"]) ** 2).mean())
    mean_fill = np.sqrt(((d["y"].mean() - truth.loc[gaps, "y"]) ** 2).mean())
    assert smart < mean_fill / 3


def test_preserve_distribution_keeps_the_spread():
    truth, d = make()
    d.loc[np.random.default_rng(9).random(N) < 0.4, "w"] = np.nan
    out = SmartImputer(random_state=0, strategy={"w": "auto"}).fit_transform(d)
    assert abs(out["w"].std() - truth["w"].std()) < 0.1


def test_forced_strategies():
    _, d = make()
    for name in ("mean", "median", "random_sample", "knn", "linear_regression",
                 "kernel_regression", "yeo_johnson"):
        imp = SmartImputer(strategy=name, random_state=0)
        out = imp.fit_transform(d[["x", "y", "w", "sk"]])
        assert out.isna().sum().sum() == 0
        assert imp.report_.columns["y"].chosen == name
    out = SmartImputer(strategy={"y": "median"}, random_state=0).fit(d)
    assert out.report_.columns["y"].chosen == "median"


def test_unknown_strategy_is_an_error():
    _, d = make()
    with pytest.raises(ValueError):
        SmartImputer(strategy="magic").fit(d)


def test_incompatible_forced_strategy_falls_back_with_warning():
    _, d = make()
    imp = SmartImputer(strategy="mean", random_state=0).fit(d)
    assert imp.report_.columns["grp"].chosen in ("mode", "proportional", "knn", "naive_bayes")
    assert imp.report_.columns["grp"].warnings


def test_drop_rule_drops_only_when_safe():
    r = np.random.default_rng(3)
    df = pd.DataFrame({"a": r.normal(size=N), "b": r.normal(size=N)})
    df.loc[r.choice(N, 10, replace=False), "a"] = np.nan   # 1%, unrelated
    imp = SmartImputer(drop_na=True, random_state=0)
    out = imp.fit_transform(df)
    assert len(out) == N - 10 and out.isna().sum().sum() == 0
    assert imp.report_.dropped_rows == 10
    # too many missing: do not drop
    df.loc[r.choice(N, 200, replace=False), "a"] = np.nan
    imp = SmartImputer(drop_na=True, random_state=0)
    out = imp.fit_transform(df)
    assert len(out) == N and out.isna().sum().sum() == 0
    assert "not dropping" in imp.report_.drop_decision


def test_drop_rule_refuses_when_gaps_depend_on_other_columns():
    r = np.random.default_rng(4)
    x = r.normal(size=N)
    df = pd.DataFrame({"x": x, "a": r.normal(size=N)})
    df.loc[np.argsort(-x)[:20], "a"] = np.nan   # gaps only where x is largest (2%)
    imp = SmartImputer(drop_na=True, random_state=0)
    out = imp.fit_transform(df)
    assert len(out) == N
    assert "related" in imp.report_.drop_decision


def test_indicator_columns():
    _, d = make()
    out = SmartImputer(add_indicator=True, random_state=0).fit_transform(d)
    assert "y_was_missing" in out and out["y_was_missing"].sum() == d["y"].isna().sum()
    assert "x_was_missing" not in out


def test_ordinal_columns_come_back_as_valid_labels():
    _, d = make()
    out = SmartImputer(random_state=0, ordinal_columns={"size": ["S", "M", "L"]}).fit_transform(d)
    assert set(out["size"]) <= {"S", "M", "L"}
    bad = d.copy()
    bad.loc[0, "size"] = "XXL"
    with pytest.raises(ValueError):
        SmartImputer(ordinal_columns={"size": ["S", "M", "L"]}).fit(bad)


def test_fit_on_train_transform_on_test():
    _, d = make()
    train, test = d.iloc[:800], d.iloc[800:]
    imp = SmartImputer(random_state=0).fit(train)
    out = imp.transform(test)
    assert out.isna().sum().sum() == 0 and len(out) == len(test)
    new = test.copy()
    new.loc[new.index[0], "x"] = np.nan      # a column that had no gaps while fitting
    assert imp.transform(new).isna().sum().sum() == 0


def test_reproducible_with_random_state():
    _, d = make()
    a = SmartImputer(random_state=7).fit_transform(d)
    b = SmartImputer(random_state=7).fit_transform(d)
    assert a.equals(b)


def test_report_and_summary():
    _, d = make()
    imp = SmartImputer(random_state=0).fit(d)
    text = str(imp.report_)
    assert "MNAR" in text and "method:" in text
    summary = imp.summary()
    assert set(summary["column"]) == {"y", "w", "sk", "grp", "ind", "size"}
    assert not imp.report_.columns["y"].scores_frame().empty


def test_edge_cases():
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1.0, 2.0, 3.0]})
    imp = SmartImputer().fit(df)
    assert imp.report_.columns["a"].chosen == "none"
    complete = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert SmartImputer().fit_transform(complete).equals(complete)
    small = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 5.0, 6.0]})
    assert SmartImputer(random_state=0).fit_transform(small).isna().sum().sum() == 0
    with pytest.raises(TypeError):
        SmartImputer().fit(np.array([[1.0, np.nan]]))
    dated = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", None, "2020-01-03"]), "v": [1.0, np.nan, 3.0]})
    out = SmartImputer(random_state=0).fit_transform(dated)
    assert out["v"].isna().sum() == 0 and out["d"].isna().sum() == 1


def test_boolean_and_integer_label_columns():
    r = np.random.default_rng(6)
    df = pd.DataFrame({"x": r.normal(size=300), "flag": r.choice([True, False], size=300).astype(object),
                       "code": r.choice([0.0, 1.0, 2.0], size=300)})
    df.loc[::7, "flag"] = np.nan
    df.loc[::9, "code"] = np.nan
    out = SmartImputer(categorical_columns=["code"], random_state=0).fit_transform(df)
    assert out.isna().sum().sum() == 0
    assert set(out["code"]) <= {0.0, 1.0, 2.0}
