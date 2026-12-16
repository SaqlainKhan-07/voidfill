"""Compare VoidFill with scikit-learn's imputers on well-known datasets.

Needs:  pip install scikit-learn scipy matplotlib
Run:    python benchmarks/run_benchmark.py            (quick)
        python benchmarks/run_benchmark.py --repeats 5 --plots

How it works: take a COMPLETE dataset, hide some cells (MCAR or MAR), let each
imputer fill them, and compare with the values we hid. Lower is better for
every metric.

  nrmse     root-mean-square error / std of the column      (accuracy)
  ks        distance between imputed and true value curves  (does the shape survive?)
  corr_err  mean |correlation after - correlation before|   (are relationships kept?)
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

from voidfill import SmartImputer
from voidfill.stats import ks_statistic

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------
# datasets (all ship with scikit-learn, so no download is needed)
# ----------------------------------------------------------------------
def load_datasets():
    out = {}
    out["diabetes"] = datasets.load_diabetes(as_frame=True).frame.drop(columns=["target"])
    out["wine"] = datasets.load_wine(as_frame=True).frame.drop(columns=["target"])
    bc = datasets.load_breast_cancer(as_frame=True).frame.drop(columns=["target"])
    out["breast_cancer"] = bc.iloc[:, :10]
    out["iris"] = datasets.load_iris(as_frame=True).frame.drop(columns=["target"])
    return out


# ----------------------------------------------------------------------
# making gaps
# ----------------------------------------------------------------------
def make_gaps(df, rate, mechanism, rng):
    """Returns a boolean DataFrame: True where a value is hidden."""
    n, cols = len(df), list(df.columns)
    hidden = pd.DataFrame(False, index=df.index, columns=cols)
    corr = df.corr().abs().to_numpy()
    for j, col in enumerate(cols):
        if mechanism == "MCAR":
            p = np.full(n, rate)
        else:  # MAR: probability depends on the value of the most related OTHER column
            order = np.argsort(-corr[j])
            driver = df[cols[next(k for k in order if k != j)]].to_numpy()
            z = (driver - driver.mean()) / driver.std()
            lo, hi = -20.0, 20.0
            for _ in range(60):                       # find the shift that gives the target rate
                mid = (lo + hi) / 2
                if (1 / (1 + np.exp(-(2 * z + mid)))).mean() > rate:
                    hi = mid
                else:
                    lo = mid
            p = 1 / (1 + np.exp(-(2 * z + lo)))
        hidden[col] = rng.random(n) < p
    # never hide a whole row
    full = hidden.all(axis=1)
    hidden.loc[full, cols[0]] = False
    return hidden


# ----------------------------------------------------------------------
# imputers under test
# ----------------------------------------------------------------------
def sk_wrap(imputer, scale=False):
    def run(df):
        data = df.to_numpy()
        if scale:
            sc = StandardScaler()
            filled = sc.inverse_transform(imputer.fit_transform(sc.fit_transform(data)))
        else:
            filled = imputer.fit_transform(data)
        return pd.DataFrame(filled, columns=df.columns, index=df.index)
    return run


IMPUTERS = {
    "VoidFill (auto)": lambda df, seed: SmartImputer(random_state=seed).fit_transform(df),
    "VoidFill (accuracy-first)": lambda df, seed: SmartImputer(
        random_state=seed, preserve_distribution=False).fit_transform(df),
    "sklearn SimpleImputer mean": lambda df, seed: sk_wrap(SimpleImputer(strategy="mean"))(df),
    "sklearn SimpleImputer median": lambda df, seed: sk_wrap(SimpleImputer(strategy="median"))(df),
    "sklearn KNNImputer": lambda df, seed: sk_wrap(KNNImputer(n_neighbors=5), scale=True)(df),
    "sklearn IterativeImputer": lambda df, seed: sk_wrap(
        IterativeImputer(max_iter=10, random_state=seed))(df),
}


# ----------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------
def evaluate(truth, filled, hidden):
    nrmse, ks = [], []
    for col in truth.columns:
        m = hidden[col].to_numpy()
        if m.sum() < 3:
            continue
        t, p = truth.loc[m, col].to_numpy(), filled.loc[m, col].to_numpy()
        nrmse.append(np.sqrt(np.mean((p - t) ** 2)) / truth[col].std())
        ks.append(ks_statistic(p, t))
    corr_err = np.abs(filled.corr().to_numpy() - truth.corr().to_numpy()).mean()
    return float(np.mean(nrmse)), float(np.mean(ks)), float(corr_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--out", default="benchmarks/results")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds_name, truth in load_datasets().items():
        for mechanism in ("MCAR", "MAR"):
            for rate in args.rates:
                for rep in range(args.repeats):
                    rng = np.random.default_rng(1000 * rep + int(rate * 100))
                    hidden = make_gaps(truth, rate, mechanism, rng)
                    damaged = truth.mask(hidden)
                    for name, run in IMPUTERS.items():
                        t0 = time.time()
                        try:
                            filled = run(damaged, rep)
                            nrmse, ks, corr = evaluate(truth, filled, hidden)
                        except Exception as exc:  # keep going if one imputer breaks
                            print("failed:", name, ds_name, exc)
                            continue
                        rows.append(dict(dataset=ds_name, mechanism=mechanism, rate=rate,
                                         repeat=rep, imputer=name, nrmse=nrmse, ks=ks,
                                         corr_err=corr, seconds=time.time() - t0))
                print(f"done: {ds_name} {mechanism} {rate:.0%}")
    results = pd.DataFrame(rows)
    results.to_csv(outdir / "results.csv", index=False)

    summary = (results.groupby("imputer")[["nrmse", "ks", "corr_err", "seconds"]]
               .mean().sort_values("nrmse").round(3))
    print("\nAverage over all datasets, mechanisms and rates (lower is better):\n")
    print(summary.to_string())
    by_mech = results.pivot_table(index="imputer", columns="mechanism", values="nrmse").round(3)
    print("\nNRMSE by missingness mechanism:\n")
    print(by_mech.to_string())
    with open(outdir / "summary.md", "w") as f:
        f.write("## Average over all runs (lower is better)\n\n")
        f.write(summary.to_markdown() + "\n\n## NRMSE by mechanism\n\n")
        f.write(by_mech.to_markdown() + "\n")
    if args.plots:
        make_plots(results, outdir)


def make_plots(results, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, title in zip(axes, ["nrmse", "ks", "corr_err"],
                                 ["Accuracy (NRMSE)", "Shape kept (KS gap)", "Relationships kept (corr. error)"]):
        s = results.groupby("imputer")[metric].mean().sort_values()
        ax.barh(s.index, s.values)
        ax.set_title(title)
        ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(outdir / "comparison.png", dpi=130)
    plt.close()

    # how each imputer fills one column: histogram of the filled values vs the truth
    truth = load_datasets()["diabetes"]
    rng = np.random.default_rng(0)
    hidden = make_gaps(truth, 0.3, "MCAR", rng)
    damaged = truth.mask(hidden)
    col = "bmi"
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, (name, run) in zip(axes.ravel(), IMPUTERS.items()):
        filled = run(damaged, 0)
        m = hidden[col].to_numpy()
        ax.hist(truth.loc[m, col], bins=25, alpha=0.5, label="true hidden values", density=True)
        ax.hist(filled.loc[m, col], bins=25, alpha=0.5, label="imputed values", density=True)
        ax.set_title(name)
    axes[0, 0].legend()
    plt.suptitle("Diabetes / bmi, 30% MCAR: do the imputed values look like the real ones?")
    plt.tight_layout()
    plt.savefig(outdir / "distributions.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
