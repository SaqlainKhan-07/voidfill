"""Step 7: mask-and-score.

We can't score a method on the real gaps (we don't know the true answers).
So we hide some KNOWN values, let each candidate fill them, and compare
with the truth. Repeating this with different random masks stops one lucky
mask from picking the wrong winner.
"""
from dataclasses import dataclass

import numpy as np

from .encoding import column_kind, to_float, to_object
from .missingness import missingness_probabilities
from .registry import METHODS
from .stats import ks_statistic, std, tv_distance


@dataclass
class CandidateScore:
    name: str
    score: float          # error + distribution_weight * distribution_gap (lower is better)
    score_std: float      # spread of the score over the mask rounds
    error: float          # NRMSE (numeric) or 1 - accuracy (categorical)
    gap: float            # KS distance (numeric) or total-variation distance (categorical)
    n_failed: int = 0
    complexity: int = 0


def _metrics(kind, truth, pred, spread):
    if kind == "numeric":
        error = float(np.sqrt(np.mean((pred - truth) ** 2)) / spread)
        return error, ks_statistic(pred, truth)
    error = float(np.mean([p != t for p, t in zip(pred, truth)]))
    return error, tv_distance(list(pred), list(truth))


def score_candidates(frame, column, predictors, names, *, rng, n_rounds=5,
                     mask_fraction=0.15, distribution_weight=2.0, stochastic=True,
                     scale=True, depends_on=None, min_observed=20):
    """Score each candidate method for one column. Returns a list of CandidateScore."""
    frame = frame.reset_index(drop=True)
    kind = column_kind(frame[column])
    original = to_float(frame[column]) if kind == "numeric" else to_object(frame[column])
    observed = np.where(~frame[column].isna().to_numpy())[0]
    if len(observed) < min_observed:
        return []
    n_mask = int(round(len(observed) * mask_fraction))
    n_mask = max(3, min(n_mask, len(observed) - 10))
    if kind == "numeric":
        spread = std(original[observed]) or 1.0
    else:
        spread = 1.0

    probs = None
    if depends_on:  # hide values in the same kind of rows where real gaps happen
        p = missingness_probabilities(frame, column, depends_on)[observed] + 1e-3
        probs = p / p.sum()

    results = {n: {"scores": [], "errors": [], "gaps": [], "failed": 0} for n in names}
    for _ in range(n_rounds):
        hidden = rng.choice(observed, size=n_mask, replace=False, p=probs)
        work = frame.copy()
        masked = original.copy()
        masked[hidden] = np.nan
        work[column] = masked if kind == "numeric" else \
            np.array(masked, dtype=object)
        truth = original[hidden]
        for name in names:
            spec = METHODS[name]
            seed = int(rng.integers(2 ** 31 - 1))
            try:
                imputer = spec.build(column, predictors, stochastic, scale, seed)
                sub = work[[column] + predictors] if spec.uses_predictors else work[[column]]
                filled = imputer.fit(sub).transform(sub)[column].to_numpy()[hidden]
                if kind == "numeric":
                    filled = filled.astype(float)
                    if np.isnan(filled).any():
                        raise ValueError("imputer left gaps")
                error, gap = _metrics(kind, truth, filled, spread)
            except Exception:
                results[name]["failed"] += 1
                continue
            results[name]["errors"].append(error)
            results[name]["gaps"].append(gap)
            results[name]["scores"].append(error + distribution_weight * gap)

    out = []
    for name, r in results.items():
        if not r["scores"]:
            continue
        out.append(CandidateScore(
            name, float(np.mean(r["scores"])), float(np.std(r["scores"])),
            float(np.mean(r["errors"])), float(np.mean(r["gaps"])), r["failed"],
            METHODS[name].complexity))
    return sorted(out, key=lambda s: s.score)


def pick_winner(scores):
    """Lowest score wins, but anything within one std of it counts as a tie.

    Among tied methods the simplest one is chosen (mean before regression, etc.),
    so a fancy method has to earn its place.
    Returns (CandidateScore, reason).
    """
    best = scores[0]
    tolerance = best.score_std
    tied = [s for s in scores if s.score <= best.score + tolerance]
    winner = min(tied, key=lambda s: (s.complexity, s.score))
    if winner is best:
        reason = f"lowest score ({best.score:.3f})"
    else:
        reason = (f"within one std of the best ({best.name}, {best.score:.3f}); "
                  f"chose the simpler method ({winner.score:.3f})")
    return winner, reason
