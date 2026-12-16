"""The menu of imputation methods and the rules that propose candidates."""
from dataclasses import dataclass

from .imputers import (KernelRegressionImputer, KNNImputer, LinearRegressionImputer,
                       MeanImputer, MedianImputer, ModeImputer, NaiveBayesImputer,
                       ProportionalImputer, RandomSampleImputer, YeoJohnsonImputer)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    kinds: tuple
    uses_predictors: bool
    complexity: int          # lower = simpler; used to break near-ties
    description: str
    builder: object

    def build(self, target, predictors, stochastic, scale, seed):
        return self.builder(target, predictors, stochastic, scale, seed)


def _spec(name, kinds, uses_predictors, complexity, description, builder):
    return name, MethodSpec(name, kinds, uses_predictors, complexity, description, builder)


METHODS = dict([
    _spec("mean", ("numeric",), False, 1, "column mean",
          lambda t, p, st, sc, seed: MeanImputer()),
    _spec("median", ("numeric",), False, 1, "column median",
          lambda t, p, st, sc, seed: MedianImputer()),
    _spec("random_sample", ("numeric",), False, 2, "random known value (keeps spread)",
          lambda t, p, st, sc, seed: RandomSampleImputer(random_state=seed)),
    _spec("yeo_johnson", ("numeric",), False, 2, "Yeo-Johnson transform, fill, back-transform",
          lambda t, p, st, sc, seed: YeoJohnsonImputer(stochastic=st, random_state=seed)),
    _spec("linear_regression", ("numeric",), True, 3, "regression on related columns",
          lambda t, p, st, sc, seed: LinearRegressionImputer(t, p, noise=st, random_state=seed)),
    _spec("kernel_regression", ("numeric",), True, 4, "non-linear kernel smoother",
          lambda t, p, st, sc, seed: KernelRegressionImputer(t, p, noise=st, random_state=seed)),
    _spec("knn", ("numeric", "categorical"), True, 4, "k nearest similar rows",
          lambda t, p, st, sc, seed: KNNImputer(t, p, scale=sc, sample=st, random_state=seed)),
    _spec("mode", ("categorical",), False, 1, "most common label",
          lambda t, p, st, sc, seed: ModeImputer()),
    _spec("proportional", ("categorical",), False, 2, "labels shared out by observed ratios",
          lambda t, p, st, sc, seed: ProportionalImputer(random_state=seed)),
    _spec("naive_bayes", ("categorical",), True, 3, "most probable class given other columns",
          lambda t, p, st, sc, seed: NaiveBayesImputer(t, p, sample=st, random_state=seed)),
])


def candidate_names(kind, predictors, predictor_kinds, skewed):
    """Rules propose; the scorer decides."""
    if kind == "numeric":
        names = ["mean", "median", "random_sample"]
        if skewed:
            names.append("yeo_johnson")
        if predictors:
            names += ["linear_regression", "knn"]
            if any(predictor_kinds[p] == "numeric" for p in predictors):
                names.append("kernel_regression")
    else:
        names = ["mode", "proportional"]
        if predictors:
            names += ["naive_bayes", "knn"]
    return names
