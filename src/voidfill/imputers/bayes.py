import math

import numpy as np
import pandas as pd

from ..encoding import column_kind, is_numeric_series, to_float, to_object
from .targeted import TargetedImputer


class NaiveBayesImputer(TargetedImputer):
    """Fills a categorical column by asking: which class is most probable?

    posterior(class) ~ prior(class) * product over predictors of likelihood
    - categorical predictor: P(level | class) with add-one (Laplace) smoothing
    - numeric predictor    : a normal curve fitted inside each class
    Predictors that are missing for a row are simply left out of the product.
    sample=True picks a class at random with the posterior probabilities, which
    keeps the class mix realistic instead of always choosing the winner.
    """

    target_kinds = ("categorical",)

    def __init__(self, target=None, predictors=None, sample=False, random_state=None):
        super().__init__(target, predictors, random_state)
        self.sample = sample

    def _fit_target(self, data, target, predictors):
        labels = to_object(data[target])
        seen = ~pd.isna(labels)
        classes = sorted({v for v in labels[seen]}, key=str)
        if len(classes) < 1 or seen.sum() < 5:
            raise ValueError(f"Not enough observed rows for naive Bayes on '{target}'")
        y = np.array([classes.index(v) for v in labels[seen]])
        counts = np.bincount(y, minlength=len(classes)).astype(float)
        log_prior = np.log(counts / counts.sum())
        parts = []
        for col in predictors:
            if is_numeric_series(data[col]):
                x = to_float(data[col])[seen]
                mus, variances = np.zeros(len(classes)), np.ones(len(classes))
                overall = np.nanvar(x) if np.isfinite(x).any() else 1.0
                floor = max(overall * 1e-3, 1e-9)
                for c in range(len(classes)):
                    xc = x[(y == c) & ~np.isnan(x)]
                    if len(xc) >= 2:
                        mus[c], variances[c] = xc.mean(), max(xc.var(), floor)
                    else:
                        mus[c] = xc.mean() if len(xc) else np.nanmean(x)
                        variances[c] = max(overall, floor)
                parts.append(("num", col, mus, variances))
            else:
                arr = to_object(data[col])[seen]
                levels = sorted({v for v in arr if not pd.isna(v)}, key=str)
                lookup = {v: i for i, v in enumerate(levels)}
                table = np.ones((len(classes), len(levels) + 1))  # +1 = unseen level
                for v, c in zip(arr, y):
                    if not pd.isna(v):
                        table[c, lookup[v]] += 1
                table /= table.sum(axis=1, keepdims=True)
                parts.append(("cat", col, lookup, np.log(table)))
        return {"classes": classes, "log_prior": log_prior, "parts": parts}

    def _predict_target(self, data, target, model, gaps):
        n_rows = int(gaps.sum())
        n_classes = len(model["classes"])
        log_post = np.tile(model["log_prior"], (n_rows, 1))
        for part in model["parts"]:
            if part[0] == "num":
                _, col, mus, variances = part
                x = to_float(data[col])[gaps]
                ok = ~np.isnan(x)
                ll = -0.5 * np.log(2 * math.pi * variances) \
                    - (x[ok, None] - mus[None, :]) ** 2 / (2 * variances)
                log_post[ok] += ll
            else:
                _, col, lookup, log_table = part
                arr = to_object(data[col])[gaps]
                for i, v in enumerate(arr):
                    if not pd.isna(v):
                        log_post[i] += log_table[:, lookup.get(v, log_table.shape[1] - 1)]
        log_post -= log_post.max(axis=1, keepdims=True)
        post = np.exp(log_post)
        post /= post.sum(axis=1, keepdims=True)
        if self.sample:
            rng = self._rng()
            picks = np.array([rng.choice(n_classes, p=p) for p in post])
        else:
            picks = post.argmax(axis=1)
        labels = np.empty(n_rows, dtype=object)
        for i, c in enumerate(picks):
            labels[i] = model["classes"][c]
        return labels
