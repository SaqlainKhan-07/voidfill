import numpy as np
import pandas as pd

from ..encoding import column_kind, is_numeric_series, observed_labels, to_float, to_object
from .targeted import TargetedImputer


class KNNImputer(TargetedImputer):
    """Fills a gap with the answer of the k most similar rows.

    Distance between two rows (only features present in BOTH are used):

        d^2 = (p / p_present) * sum over present features of delta^2

    delta = difference of the two values for a numeric feature (standardized
    first when scale=True), and 0 or 1 (same or different) for a categorical
    feature. p / p_present re-scales for the features that were skipped.

    Numeric target     -> weighted mean of the neighbors  (or one random neighbor)
    Categorical target -> weighted vote of the neighbors  (or a weighted random pick)
    weights="distance" gives closer neighbors more say; "uniform" is a plain average/vote.
    sample=True keeps the natural spread of the data (hot-deck style).
    """

    target_kinds = ("numeric", "categorical")

    def __init__(self, target=None, predictors=None, k=5, scale=True,
                 weights="distance", sample=False, random_state=None):
        super().__init__(target, predictors, random_state)
        self.k = k
        self.scale = scale
        self.weights = weights
        self.sample = sample

    # ----- turning predictor columns into comparable arrays ----------------
    def _prepare(self, data, spec):
        num_cols, cat_cols = spec["num"], spec["cat"]
        n = len(data)
        num = np.full((n, len(num_cols)), np.nan)
        for j, (col, mu, sd) in enumerate(num_cols):
            num[:, j] = (to_float(data[col]) - mu) / sd
        cat = np.full((n, len(cat_cols)), -1, dtype=int)
        for j, (col, mapping) in enumerate(cat_cols):
            arr = to_object(data[col])
            for i, v in enumerate(arr):
                if not pd.isna(v):
                    cat[i, j] = mapping.get(v, -1)
        return num, cat

    def _fit_target(self, data, target, predictors):
        spec = {"num": [], "cat": []}
        for col in predictors:
            if is_numeric_series(data[col]):
                x = to_float(data[col])
                known = x[~np.isnan(x)]
                mu = float(known.mean()) if len(known) else 0.0
                sd = float(known.std()) if len(known) else 1.0
                if not self.scale or sd == 0:
                    sd = 1.0
                if not self.scale:
                    mu = 0.0
                spec["num"].append((col, mu, sd))
            else:
                labels = sorted({v for v in observed_labels(data[col])}, key=str)
                spec["cat"].append((col, {v: i for i, v in enumerate(labels)}))
        num, cat = self._prepare(data, spec)
        kind = column_kind(data[target])
        if kind == "numeric":
            y = to_float(data[target])
            seen = ~np.isnan(y)
            classes = None
            y_seen = y[seen]
        else:
            arr = to_object(data[target])
            seen = ~pd.isna(arr)
            classes = sorted({v for v in arr[seen]}, key=str)
            lookup = {v: i for i, v in enumerate(classes)}
            y_seen = np.array([lookup[v] for v in arr[seen]], dtype=int)
        if seen.sum() < 2:
            raise ValueError(f"Not enough observed rows for KNN on '{target}'")
        return {"spec": spec, "num": num[seen], "cat": cat[seen], "y": y_seen,
                "classes": classes, "kind": kind}

    # ----- neighbour search -------------------------------------------------
    def _nearest(self, q_num, q_cat, model, k):
        d_num, d_cat = model["num"], model["cat"]
        n_donors = len(d_num)
        p = q_num.shape[1] + q_cat.shape[1]
        m = len(q_num)
        idx = np.empty((m, k), dtype=int)
        dist = np.empty((m, k))
        chunk = max(1, int(3_000_000 // (n_donors * (p + 1))))
        for s in range(0, m, chunk):
            qn, qc = q_num[s:s + chunk], q_cat[s:s + chunk]
            diff = qn[:, None, :] - d_num[None, :, :]
            ok_num = ~np.isnan(diff)
            sq = np.where(ok_num, diff, 0.0) ** 2
            total = sq.sum(axis=2)
            present = ok_num.sum(axis=2)
            if qc.shape[1]:
                ok_cat = (qc[:, None, :] >= 0) & (d_cat[None, :, :] >= 0)
                differs = ok_cat & (qc[:, None, :] != d_cat[None, :, :])
                total = total + differs.sum(axis=2)
                present = present + ok_cat.sum(axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                d2 = np.where(present > 0, total * p / present, np.inf)
            part = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < n_donors else \
                np.tile(np.arange(n_donors), (len(qn), 1))
            part_d = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(part_d, axis=1)
            idx[s:s + chunk] = np.take_along_axis(part, order, axis=1)
            dist[s:s + chunk] = np.sqrt(np.take_along_axis(part_d, order, axis=1))
        return idx, dist

    def _predict_target(self, data, target, model, gaps):
        q_num, q_cat = self._prepare(data, model["spec"])
        q_num, q_cat = q_num[gaps], q_cat[gaps]
        k = min(self.k, len(model["y"]))
        idx, dist = self._nearest(q_num, q_cat, model, k)
        usable = np.isfinite(dist)
        if self.weights == "distance":
            w = np.where(usable, 1.0 / (dist + 1e-6), 0.0)
        else:
            w = usable.astype(float)
        rng = self._rng()
        y = model["y"]
        out_num = []
        out_cat = []
        for i in range(len(idx)):
            wi, yi = w[i], y[idx[i]]
            if wi.sum() == 0:  # no overlapping features: fall back to all donors
                wi, yi = np.ones(len(y)), y
            if model["kind"] == "numeric":
                if self.sample:
                    out_num.append(rng.choice(yi, p=wi / wi.sum()))
                else:
                    out_num.append((wi * yi).sum() / wi.sum())
            else:
                votes = np.bincount(yi.astype(int), weights=wi, minlength=len(model["classes"]))
                if self.sample:
                    out_cat.append(rng.choice(len(votes), p=votes / votes.sum()))
                else:
                    out_cat.append(int(np.argmax(votes)))
        if model["kind"] == "numeric":
            return np.array(out_num)
        labels = np.empty(len(out_cat), dtype=object)
        for i, c in enumerate(out_cat):
            labels[i] = model["classes"][c]
        return labels
