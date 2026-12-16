import numpy as np
import pandas as pd
from voidfill.imputers import MeanImputer, MedianImputer


def test_mean():
    data = pd.DataFrame({"a": [1.0, 2.0, np.nan, 5.0]})
    result = MeanImputer().fit_transform(data)
    assert result["a"][2] == 8 / 3  # (1 + 2 + 5) / 3


def test_median_odd_count():
    data = pd.DataFrame({"a": [1.0, 9.0, np.nan, 3.0]})
    result = MedianImputer().fit_transform(data)
    assert result["a"][2] == 3.0  # known values 1, 3, 9 -> middle is 3


def test_median_even_count():
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0, 10.0, np.nan]})
    result = MedianImputer().fit_transform(data)
    assert result["a"][4] == 2.5  # middle two are 2 and 3 -> 2.5


def test_matches_pandas():
    # Compare our math with pandas on 100 random numbers
    rng = np.random.default_rng(0)
    numbers = rng.normal(size=100)
    numbers[::7] = np.nan  # make some gaps
    data = pd.DataFrame({"a": numbers})

    our_mean = MeanImputer().fit(data).fill_values_["a"]
    our_median = MedianImputer().fit(data).fill_values_["a"]

    assert np.isclose(our_mean, data["a"].mean())
    assert np.isclose(our_median, data["a"].median())


def test_train_values_used_on_test_data():
    # Test data must be filled with the TRAINING mean (no data leakage)
    train = pd.DataFrame({"a": [1.0, 3.0]})
    test = pd.DataFrame({"a": [np.nan, 100.0]})
    result = MeanImputer().fit(train).transform(test)
    assert result["a"][0] == 2.0


def test_random_sample_uses_only_known_values():
    from voidfill.imputers import RandomSampleImputer
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan]})
    result = RandomSampleImputer(random_state=0).fit_transform(data)
    assert not result["a"].isna().any()
    assert set(result["a"][3:]).issubset({1.0, 2.0, 3.0})


def test_random_sample_keeps_spread_better_than_mean():
    from voidfill.imputers import RandomSampleImputer
    rng = np.random.default_rng(1)
    numbers = rng.normal(0, 1, size=2000)
    numbers[:600] = np.nan  # 30% missing
    data = pd.DataFrame({"a": numbers})
    mean_std = MeanImputer().fit_transform(data)["a"].std()
    random_std = RandomSampleImputer(random_state=0).fit_transform(data)["a"].std()
    assert abs(random_std - 1) < abs(mean_std - 1)


def test_random_sample_same_seed_same_result():
    from voidfill.imputers import RandomSampleImputer
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, np.nan]})
    r1 = RandomSampleImputer(random_state=5).fit_transform(data)
    r2 = RandomSampleImputer(random_state=5).fit_transform(data)
    assert r1.equals(r2)
