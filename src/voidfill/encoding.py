"""Turn mixed-type columns into a plain number matrix for the math models."""
import numpy as np
import pandas as pd


def is_numeric_series(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def column_kind(series):
    return "numeric" if is_numeric_series(series) else "categorical"


def to_float(series):
    """Series -> float array with NaN for gaps (works for nullable dtypes too)."""
    return series.to_numpy(dtype=float, na_value=np.nan)


def to_object(series):
    return series.to_numpy(dtype=object, na_value=np.nan)


def count_values(values):
    """Count each label. Returns a list of (label, count), biggest first.

    Ties are broken by the label's text, so the answer never depends on row order.
    """
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))


def observed_labels(series):
    arr = to_object(series)
    return arr[~pd.isna(arr)]


def assign_values(frame, column, gaps, values):
    """Write imputed values into the gap rows of one column."""
    if is_numeric_series(frame[column]):
        if pd.api.types.is_extension_array_dtype(frame[column]):
            frame[column] = frame[column].astype(float)
        if isinstance(values, np.ndarray) and values.dtype == object:
            values = values.astype(float)  # numbers that were handled as labels
    frame.loc[gaps, column] = values


class DesignEncoder:
    """Learns how to build a numeric matrix from chosen columns.

    - numeric column: centered and divided by its std (gaps become 0 = the mean)
    - categorical column: one-hot columns; the most common level is the
      baseline (all zeros). Gaps and unseen labels also become the baseline.
    """

    def __init__(self, scale=True, numeric_only=False, max_levels=30):
        self.scale = scale
        self.numeric_only = numeric_only
        self.max_levels = max_levels

    def fit(self, data, columns):
        self.spec_ = []
        for col in columns:
            series = data[col]
            if is_numeric_series(series):
                x = to_float(series)
                known = x[~np.isnan(x)]
                mu = float(known.mean()) if len(known) else 0.0
                sd = float(known.std()) if len(known) else 1.0
                if sd == 0:
                    sd = 1.0
                if self.scale:
                    self.spec_.append(("num", col, mu, sd, 0.0))
                else:
                    self.spec_.append(("num", col, 0.0, 1.0, mu))
            elif not self.numeric_only:
                ranked = count_values(observed_labels(series))
                levels = [label for label, _ in ranked][: self.max_levels]
                self.spec_.append(("cat", col, levels[1:]))  # drop the baseline
        self.n_features_ = sum(1 if s[0] == "num" else len(s[2]) for s in self.spec_)
        return self

    def transform(self, data):
        blocks = []
        n = len(data)
        for spec in self.spec_:
            if spec[0] == "num":
                _, col, center, scale, fill = spec
                x = to_float(data[col])
                z = (x - center) / scale
                z[np.isnan(x)] = (fill - center) / scale
                blocks.append(z.reshape(n, 1))
            else:
                _, col, levels = spec
                arr = to_object(data[col])
                for level in levels:
                    blocks.append((arr == level).astype(float).reshape(n, 1))
        if not blocks:
            return np.zeros((n, 0))
        return np.hstack(blocks)
