"""SmartImputer: profile -> diagnose -> (drop?) -> propose -> score -> pick -> fill."""
import numpy as np
import pandas as pd

from .encoding import assign_values, column_kind, is_numeric_series, to_float, to_object
from .missingness import diagnose_missingness
from .profiler import profile_columns, rank_predictors
from .registry import METHODS, candidate_names
from .report import ColumnReport, ImputationReport
from .scorer import pick_winner, score_candidates
from .stats import mean as _mean


class SmartImputer:
    """Fills missing values column by column, choosing the best method for each.

    Parameters
    ----------
    strategy : "auto" (default), a method name (see ``voidfill.METHODS``), or a
        dict {column: method_name}. In "auto" mode every candidate is scored by
        hiding known values and the best one wins.
    drop_na : drop rows with gaps instead of filling them, but ONLY when every
        gap-column is under ``drop_threshold``, the rows lost stay under
        ``max_total_drop``, and no column's gaps look related to other columns.
        Rows are only dropped by ``fit_transform``; ``transform`` always fills.
    scale_num_cols : standardize numeric columns before measuring distances
        (KNN). Your data is never changed; scaling happens inside the method.
    preserve_distribution : prefer methods that keep a column's natural spread
        (random draws, noise) over methods that shrink it (mean, plain line).
    categorical_columns : numeric columns that are really labels (e.g. 0/1 codes).
    ordinal_columns : {"size": ["S", "M", "L"]} or a list of ordered pandas
        Categorical columns. They are filled as ranks, then mapped back to labels.
    add_indicator : add a ``<column>_was_missing`` column for every column that
        had gaps in the data used for fit.
    """

    def __init__(self, strategy="auto", drop_na=False, drop_threshold=0.03,
                 max_total_drop=0.05, scale_num_cols=True, preserve_distribution=True,
                 distribution_weight=2.0, categorical_columns=None, ordinal_columns=None,
                 skew_threshold=0.5, assoc_threshold=0.3, max_predictors=5,
                 max_predictor_missing=0.5, mask_fraction=0.15, n_rounds=5,
                 min_observed_for_scoring=20, max_score_rows=5000,
                 pattern_aware_masking=True, add_indicator=False, random_state=None):
        self.strategy = strategy
        self.drop_na = drop_na
        self.drop_threshold = drop_threshold
        self.max_total_drop = max_total_drop
        self.scale_num_cols = scale_num_cols
        self.preserve_distribution = preserve_distribution
        self.distribution_weight = distribution_weight
        self.categorical_columns = categorical_columns
        self.ordinal_columns = ordinal_columns
        self.skew_threshold = skew_threshold
        self.assoc_threshold = assoc_threshold
        self.max_predictors = max_predictors
        self.max_predictor_missing = max_predictor_missing
        self.mask_fraction = mask_fraction
        self.n_rounds = n_rounds
        self.min_observed_for_scoring = min_observed_for_scoring
        self.max_score_rows = max_score_rows
        self.pattern_aware_masking = pattern_aware_masking
        self.add_indicator = add_indicator
        self.random_state = random_state

    # ------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------
    def _validate(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X is empty")
        if X.columns.duplicated().any():
            raise ValueError("Column names must be unique")
        for name in self._strategy_map().values():
            if name != "auto" and name not in METHODS:
                raise ValueError(f"Unknown strategy '{name}'. Choose from {sorted(METHODS)}")

    def _strategy_map(self):
        if isinstance(self.strategy, dict):
            return self.strategy
        return {"*": self.strategy}

    def _strategy_for(self, column):
        m = self._strategy_map()
        return m.get(column, m.get("*", "auto"))

    def _setup_kinds(self, X):
        ordinal = self.ordinal_columns or {}
        if not isinstance(ordinal, dict):
            ordinal = {c: list(X[c].cat.categories) for c in ordinal}
        forced_cat = set(self.categorical_columns or [])
        self.ordinal_orders_ = {c: list(o) for c, o in ordinal.items()}
        self.kinds_, self.skipped_ = {}, []
        for col in X.columns:
            s = X[col]
            if col in self.ordinal_orders_:
                self.kinds_[col] = "numeric"
            elif col in forced_cat:
                self.kinds_[col] = "categorical"
            elif is_numeric_series(s):
                self.kinds_[col] = "numeric"
            elif (pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s)
                  or isinstance(s.dtype, pd.CategoricalDtype)
                  or pd.api.types.is_string_dtype(s)):
                self.kinds_[col] = "categorical"
            else:
                self.skipped_.append(col)

    def _encode(self, X):
        """Working copy: only supported columns; ordinal labels become ranks."""
        work = X[list(self.kinds_)].copy()
        for col, order in self.ordinal_orders_.items():
            mapping = {label: i for i, label in enumerate(order)}
            original = work[col].astype(object)
            codes = original.map(mapping).astype(float)
            unknown = (~original.isna()) & codes.isna()
            if unknown.any():
                bad = original[unknown].iloc[0]
                raise ValueError(f"Column '{col}' has label '{bad}' that is not in its order")
            work[col] = codes
        return work

    def _decode(self, col, values):
        order = self.ordinal_orders_[col]
        idx = np.clip(np.rint(np.asarray(values, dtype=float)), 0, len(order) - 1).astype(int)
        return np.array(order, dtype=object)[idx]

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, X):
        self._validate(X)
        self._setup_kinds(X)
        self.columns_ = list(X.columns)
        work = self._encode(X)
        rng = np.random.default_rng(self.random_state)
        n_rows = len(work)
        report = ImputationReport(n_rows=n_rows)
        for col in self.skipped_:
            report.warnings.append(f"Column '{col}' has an unsupported type and is left untouched")

        self.indicator_cols_ = [c for c in work.columns if work[c].isna().any()]
        gap_cols = list(self.indicator_cols_)
        profiles = profile_columns(work, self.kinds_, set(self.ordinal_orders_))
        self.profiles_ = profiles
        self.missingness_ = diagnose_missingness(work, self.kinds_)

        # ----- step 5: drop rule -----------------------------------------
        self.dropping_ = False
        self.drop_mask_ = np.zeros(n_rows, dtype=bool)
        if self.drop_na and gap_cols:
            row_has_gap = work.isna().any(axis=1).to_numpy()
            worst = max(profiles[c].pct_missing for c in gap_cols)
            total = row_has_gap.mean()
            related = [c for c in gap_cols if self.missingness_[c].depends_on]
            if worst > self.drop_threshold:
                report.drop_decision = (f"not dropping: a column has {100 * worst:.1f}% missing "
                                        f"(limit {100 * self.drop_threshold:.1f}%)")
            elif total > self.max_total_drop:
                report.drop_decision = (f"not dropping: it would remove {100 * total:.1f}% of rows "
                                        f"(limit {100 * self.max_total_drop:.1f}%)")
            elif related:
                report.drop_decision = ("not dropping: gaps in " + ", ".join(related) +
                                        " are related to other columns")
            else:
                self.dropping_ = True
                self.drop_mask_ = row_has_gap
                report.dropped_rows = int(row_has_gap.sum())
                report.drop_decision = (f"dropping {report.dropped_rows} rows "
                                        f"({100 * total:.1f}%) in fit_transform")

        # ----- fallbacks: simple fills used when nothing better is fitted ----
        self.fallback_ = {}
        for col in work.columns:
            prof = profiles[col]
            if prof.n_missing == n_rows:
                continue
            if self.kinds_[col] == "numeric":
                x = to_float(work[col])
                known = x[~np.isnan(x)]
                self.fallback_[col] = (float(np.median(known)) if abs(prof.skew) >= self.skew_threshold
                                       else float(_mean(known)))
            else:
                arr = to_object(work[col])
                known = arr[~pd.isna(arr)]
                labels, counts = np.unique(np.array([str(v) for v in known]), return_counts=True)
                top = labels[int(np.argmax(counts))]
                self.fallback_[col] = next(v for v in known if str(v) == top)

        # ----- steps 3, 6-8: choose and fit a method per column ----------------
        self.imputers_, self.imputer_predictors_ = {}, {}
        for col in gap_cols:
            prof = profiles[col]
            cr = ColumnReport(col, prof.kind, prof.n_missing, prof.pct_missing,
                              prof.skew if prof.kind == "numeric" else None, prof.normal)
            info = self.missingness_.get(col)
            cr.missingness = info.verdict if info else ""
            report.columns[col] = cr
            if prof.n_missing == n_rows:
                cr.chosen, cr.reason = "none", "column has no observed values"
                cr.warnings.append("cannot be imputed: every value is missing")
                continue
            if self.dropping_:
                cr.chosen, cr.reason = "drop rows", report.drop_decision
                continue
            ranked = rank_predictors(work, self.kinds_, profiles, col, self.max_predictor_missing)
            strong = [r for r in ranked if r[1] >= self.assoc_threshold][: self.max_predictors]
            predictors = [r[0] for r in strong]
            cr.predictors = predictors
            self._choose_and_fit(work, col, prof, predictors, ranked, info, cr, rng)
        self.report_ = report
        self.is_fitted_ = True
        return self

    def _choose_and_fit(self, work, col, prof, predictors, ranked, info, cr, rng):
        kind = prof.kind
        stochastic = self.preserve_distribution
        default = ("median" if abs(prof.skew) >= self.skew_threshold else "mean") \
            if kind == "numeric" else "mode"
        requested = self._strategy_for(col)
        name, reason = None, ""

        if requested != "auto":
            spec = METHODS[requested]
            if kind not in spec.kinds:
                cr.warnings.append(f"strategy '{requested}' does not support {kind} columns; using auto")
            else:
                name, reason = requested, "chosen by the user"
                if spec.uses_predictors and not predictors:
                    predictors = [r[0] for r in ranked[: self.max_predictors]]
                    cr.predictors = predictors
                    if not predictors:
                        cr.warnings.append("no usable predictor columns; using the default simple method")
                        name, reason = default, "fallback (no predictors available)"

        if name is None:
            skewed = kind == "numeric" and abs(prof.skew) >= self.skew_threshold
            pred_kinds = {p: self.kinds_[p] for p in predictors}
            names = candidate_names(kind, predictors, pred_kinds, skewed)
            depends = info.depends_on if (info and self.pattern_aware_masking) else None
            # the columns the gaps depend on must be in the frame, even if they
            # are not predictors of the values themselves
            extra = [c for c, _ in (depends or []) if c not in predictors]
            frame = work[[col] + predictors + extra]
            if len(frame) > self.max_score_rows:
                keep = np.sort(rng.choice(len(frame), self.max_score_rows, replace=False))
                frame = frame.iloc[keep]
            scores = score_candidates(
                frame, col, predictors, names, rng=rng, n_rounds=self.n_rounds,
                mask_fraction=self.mask_fraction,
                distribution_weight=self.distribution_weight if stochastic else 0.0,
                stochastic=stochastic, scale=self.scale_num_cols, depends_on=depends,
                min_observed=self.min_observed_for_scoring)
            if scores:
                cr.scores = scores
                winner, reason = pick_winner(scores)
                name = winner.name
                if depends:
                    reason += "; hidden values were chosen to mimic where real gaps occur"
            else:
                name = default
                reason = "too few observed values to score methods; used a safe default"
                cr.warnings.append("fewer than "
                                   f"{self.min_observed_for_scoring} observed values: not scored")

        spec = METHODS[name]
        seed = int(rng.integers(2 ** 31 - 1))
        try:
            imputer = spec.build(col, predictors, stochastic, self.scale_num_cols, seed)
            sub = work[[col] + predictors] if spec.uses_predictors else work[[col]]
            imputer.fit(sub)
        except Exception as exc:  # a method may not be fittable on this data
            cr.warnings.append(f"'{name}' could not be fitted ({exc}); used '{default}'")
            name, reason = default, "fallback after a fitting error"
            imputer = METHODS[name].build(col, [], stochastic, self.scale_num_cols, seed)
            imputer.fit(work[[col]])
            predictors = []
        cr.chosen, cr.reason = name, reason
        self.imputers_[col] = (name, imputer)
        self.imputer_predictors_[col] = predictors if METHODS[name].uses_predictors else []

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------
    def transform(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Call fit before transform")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        missing_cols = [c for c in self.columns_ if c not in X.columns]
        if missing_cols:
            raise KeyError(f"Columns missing from X: {missing_cols}")
        X = X[self.columns_]
        work = self._encode(X)
        result = X.copy()
        for col in work.columns:
            gaps = work[col].isna().to_numpy()
            if not gaps.any():
                continue
            values = None
            if col in self.imputers_:
                name, imputer = self.imputers_[col]
                preds = self.imputer_predictors_[col]
                sub = work[[col] + preds] if METHODS[name].uses_predictors else work[[col]]
                try:
                    values = imputer.transform(sub)[col].to_numpy()[gaps]
                except Exception:
                    values = None
            if values is None:
                values = np.full(int(gaps.sum()), self.fallback_.get(col, np.nan), dtype=object)
            values = self._finish_values(col, values)
            assign_values(result, col, gaps, values)
        if self.add_indicator:
            for col in self.indicator_cols_:
                result[f"{col}_was_missing"] = X[col].isna().to_numpy()
        return result

    def _finish_values(self, col, values):
        """Fill any leftover NaN with the fallback, then decode ordinal ranks."""
        if self.kinds_[col] == "numeric":
            v = np.asarray(values, dtype=float)
            bad = np.isnan(v)
            if bad.any() and col in self.fallback_:
                v[bad] = self.fallback_[col]
            return self._decode(col, v) if col in self.ordinal_orders_ else v
        v = np.asarray(values, dtype=object)
        bad = pd.isna(v)
        if bad.any() and col in self.fallback_:
            v[bad] = self.fallback_[col]
        return v

    def fit_transform(self, X):
        self.fit(X)
        if self.dropping_:
            kept = X.loc[~self.drop_mask_]
            return self.transform(kept)
        return self.transform(X)

    # ------------------------------------------------------------------
    def summary(self):
        """One row per column with gaps: what was chosen and why."""
        return self.report_.to_frame()
