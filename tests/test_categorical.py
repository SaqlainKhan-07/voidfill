import numpy as np
import pandas as pd

from voidfill.imputers import ModeImputer, ProportionalImputer


def frame(n_gaps=30):
    labels = ["a"] * 60 + ["b"] * 30 + ["c"] * 10 + [np.nan] * n_gaps
    return pd.DataFrame({"k": pd.Series(labels, dtype=object)})


def test_mode_fills_with_most_common():
    out = ModeImputer().fit_transform(frame())
    assert out["k"].isna().sum() == 0
    assert (out["k"] == "a").sum() == 60 + 30


def test_proportional_keeps_ratios():
    out = ProportionalImputer(random_state=0).fit_transform(frame(30))
    counts = out["k"].value_counts()
    assert counts["a"] == 60 + 18 and counts["b"] == 30 + 9 and counts["c"] == 10 + 3


def test_proportional_random_mode_and_reproducible():
    imp = ProportionalImputer(exact=False, random_state=3)
    a = imp.fit_transform(frame())
    b = ProportionalImputer(exact=False, random_state=3).fit_transform(frame())
    assert a.equals(b) and a["k"].isna().sum() == 0


def test_works_on_numbers_used_as_labels_and_does_not_touch_input():
    df = pd.DataFrame({"k": [1, 1, 2, np.nan]})
    out = ModeImputer().fit_transform(df)
    assert out["k"].tolist() == [1, 1, 2, 1]
    assert df["k"].isna().sum() == 1


def test_tie_is_broken_alphabetically():
    df = pd.DataFrame({"k": pd.Series(["b", "a", np.nan], dtype=object)})
    assert ModeImputer().fit_transform(df)["k"].tolist() == ["b", "a", "a"]
