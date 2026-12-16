"""Base class for imputers that use OTHER columns to fill a target column."""
import numpy as np
import pandas as pd

from ..encoding import assign_values, column_kind


class TargetedImputer:
    """fit(data) / transform(data), like every other imputer.

    target=None     -> every supported column is filled, using all other columns.
    target="age"    -> only that column is filled.
    predictors=[..] -> which columns to learn from (default: all the others).

    Predictor columns may contain gaps themselves; each subclass copes with
    that (mean/baseline pre-fill, or skipping the missing features).
    Predictors are always read from the data you pass in, never from values
    this imputer filled, so the order of columns doesn't matter.
    """

    target_kinds = ("numeric",)

    def __init__(self, target=None, predictors=None, random_state=None):
        self.target = target
        self.predictors = predictors
        self.random_state = random_state

    # ----- subclasses fill these two in ------------------------------------
    def _fit_target(self, data, target, predictors):
        raise NotImplementedError

    def _predict_target(self, data, target, model, gaps):
        raise NotImplementedError

    # ----- shared plumbing -------------------------------------------------
    def fit(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if self.target is not None and self.target not in data.columns:
            raise KeyError(f"target '{self.target}' is not a column")
        targets = [self.target] if self.target is not None else list(data.columns)
        self.models_, self.predictors_ = {}, {}
        for t in targets:
            if column_kind(data[t]) not in self.target_kinds:
                if self.target is not None:
                    raise TypeError(
                        f"{type(self).__name__} cannot fill a {column_kind(data[t])} column ('{t}')"
                    )
                continue
            if self.target is not None and self.predictors is not None:
                preds = [p for p in self.predictors if p != t]
            else:
                preds = [c for c in data.columns if c != t]
            if not preds:
                raise ValueError(f"No predictor columns available for '{t}'")
            self.models_[t] = self._fit_target(data, t, preds)
            self.predictors_[t] = preds
        return self

    def transform(self, data):
        out = data.copy()
        for t, model in self.models_.items():
            gaps = data[t].isna().to_numpy()
            if gaps.any():
                assign_values(out, t, gaps, self._predict_target(data, t, model, gaps))
        return out

    def fit_transform(self, data):
        return self.fit(data).transform(data)

    def _rng(self):
        return np.random.default_rng(self.random_state)
