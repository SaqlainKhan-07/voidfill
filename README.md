# VoidFill

An auto-selecting missing-data imputer for pandas, **written from scratch with NumPy**.

For every column with gaps, VoidFill profiles the data, proposes several imputation
methods, tests each one by hiding known values and checking the answers, and then
fills the real gaps with the winner. You get a report that says what it chose and why.

```python
from voidfill import SmartImputer

imputer = SmartImputer(random_state=0)
filled = imputer.fit_transform(df)
print(imputer.report_)
```

## What is original, and what is standard

Every individual technique here is standard (mean, median, mode, regression, KNN,
Naive Bayes, Yeo-Johnson, kernel smoothing). VoidFill **implements all of them itself**:
no scikit-learn or SciPy is imported by the library (`pyproject.toml` lists only NumPy
and pandas). The tests compare our formulas with SciPy and scikit-learn to prove they
are correct.

What VoidFill adds is the **pipeline that chooses between them per column**.

## How it works

```
1. Validate input, find the gaps
2. Profile each column: type, % missing, skew, normality (Jarque-Bera)
3. Association between columns (Pearson, Spearman, binned eta for curves,
   Cramer's V, correlation ratio) -> a ranked predictor list per column
4. Missingness diagnostics: is "this cell is missing" related to other columns?
5. Optional drop rule (rows only, with safety limits)
6. Rules propose candidate methods for each column
7. Mask-and-score: hide known values several times, fill, compare with the truth
8. Pick the winner (a simpler method wins a near-tie)
9. Fill the real gaps (optionally with <column>_was_missing flags)
10. Report
```

### Methods (all in `voidfill/imputers`)

| Column type | Methods |
|---|---|
| numeric | mean, median, random sample, Yeo-Johnson + fill + back-transform, linear regression (+ noise), kernel regression (non-linear), KNN |
| categorical | mode, proportional (keeps class ratios), Naive Bayes, KNN |
| ordinal | filled as ranks (you give the order), mapped back to labels |

### Scoring

For each candidate: `score = error + distribution_weight * distribution_gap`

- error: NRMSE for numeric columns, `1 - accuracy` for categorical columns
- gap: Kolmogorov-Smirnov distance (numeric) or total-variation distance (categorical)
  between the imputed values and the hidden true values
- `preserve_distribution=True` (default) gives the gap a weight so methods that keep a
  column's natural spread are favoured. Mean imputation shrinks variance; random
  draws and noisy regression do not. Set it to `False` for accuracy only.
- The mask is repeated `n_rounds` times and averaged. Anything within one standard
  deviation of the best score counts as a tie and the simplest method wins.

## Options

```python
SmartImputer(
    strategy="auto",              # or "knn", "mean", ... or {"age": "median"}
    drop_na=False,                # drop rows only when it is safe (see below)
    drop_threshold=0.03,          # every gap-column must be under 3%
    max_total_drop=0.05,          # and at most 5% of all rows may be lost
    scale_num_cols=True,          # standardize inside KNN (your data is not changed)
    preserve_distribution=True,
    categorical_columns=None,     # numeric columns that are really labels
    ordinal_columns=None,         # {"size": ["S", "M", "L"]}
    add_indicator=False,          # adds <col>_was_missing columns
    random_state=None,
)
```

The drop rule only fires when all of these hold: each gap-column is under the
threshold, the total rows lost are under the cap, and no column's gaps look related to
other columns. Rows are only dropped by `fit_transform`; `transform` always fills.

Each imputer is also usable on its own, with the same `fit` / `transform` API:
`MeanImputer`, `MedianImputer`, `RandomSampleImputer`, `YeoJohnsonImputer`,
`ModeImputer`, `ProportionalImputer`, `LinearRegressionImputer`,
`KernelRegressionImputer`, `KNNImputer`, `NaiveBayesImputer`.

Fit on training data, then `transform` test data: fill values and models come from the
training set only, so nothing leaks.

## Honest limitations

- **MNAR cannot be detected from data.** VoidFill checks whether gaps depend on the
  *observed* values of other columns (which rules out MCAR). It never claims to rule
  out MNAR, and the report says so.
- Mask-and-score hides values at random (MCAR). When step 4 finds that gaps depend on
  other columns, hidden values are chosen to mimic that pattern, which reduces the
  bias but does not remove it.
- It is **single imputation**: filled values look more certain than they are. Use
  `add_indicator=True` to keep track of which cells were filled. Multiple imputation is
  a planned feature.
- Predictors that themselves have gaps are pre-filled simply (column mean / baseline
  level); there is no iterative chained-equations loop yet.
- Not yet implemented: tree-based and gradient-boosted imputers, datetime columns
  (they are left untouched with a warning), Little's MCAR test.

## Install and test

```
pip install -e ".[dev]"
pytest
```

## Benchmark

```
pip install -e ".[benchmark]"
python benchmarks/run_benchmark.py --repeats 3 --plots
```

It hides cells (MCAR and MAR) in the scikit-learn toy datasets and compares VoidFill
with `SimpleImputer`, `KNNImputer` and `IterativeImputer` on accuracy, how well the
column shape survives, and how well correlations are preserved. Results are written to
`benchmarks/results/`. Read them before making any claim: on accuracy alone,
IterativeImputer is hard to beat on these datasets.

### Latest results

4 scikit-learn toy datasets (diabetes, wine, breast cancer, iris), MCAR and MAR gaps at
10% and 30%, 3 repeats each. Lower is better. Full numbers and charts are in
`benchmarks/results/`.

| Imputer | NRMSE (accuracy) | KS gap (shape kept) | Correlation error |
|---|---|---|---|
| sklearn IterativeImputer | 0.753 | 0.250 | 0.036 |
| VoidFill (accuracy-first) | 0.782 | 0.334 | 0.041 |
| sklearn KNNImputer | 0.821 | 0.293 | 0.038 |
| VoidFill (auto, keeps spread) | 1.020 | **0.226** | 0.053 |
| sklearn SimpleImputer (mean) | 1.147 | 0.714 | 0.098 |
| sklearn SimpleImputer (median) | 1.167 | 0.687 | 0.104 |

What this shows: VoidFill clearly beats mean/median imputation, and in accuracy-first mode
it is close to IterativeImputer and ahead of KNNImputer. In default mode it deliberately
trades some accuracy for imputed values whose distribution matches the real data best.
It does **not** beat IterativeImputer on accuracy on these datasets. Small datasets and
few repeats mean small differences are within noise.
