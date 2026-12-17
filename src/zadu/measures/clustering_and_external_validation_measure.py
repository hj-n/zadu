"""Fit a projection once and score retained rows against reference labels."""

from collections.abc import Mapping
from enum import Enum
from math import dist, frexp
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from sklearn import config_context
from sklearn.cluster import DBSCAN, KMeans

from .utils.external_scores import score_partition
from .utils.validation import as_finite_2d, validate_labels, validate_positive_real

EVMMeasure = Literal["arand", "ami", "nmi", "vmeasure"]
ClusteringMethod = Literal["kmeans", "dbscan"]
NoisePolicy = Literal["exclude", "as_cluster"]
AverageMethod = Literal["arithmetic", "geometric", "min", "max"]


class _Default(Enum):
    OMITTED = "omitted"


_DEFAULT = _Default.OMITTED


def _choice(value, literal, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if value.lower() not in get_args(literal):
        raise ValueError(f"Invalid {name} '{value}'. Choose from {get_args(literal)}")
    return value.lower()


def resolve_options(
    measure,
    clustering,
    clustering_args,
    noise_policy=_DEFAULT,
    average_method=_DEFAULT,
    beta=_DEFAULT,
):
    """Resolve estimator and score options without mixing their namespaces."""
    name = _choice(measure, EVMMeasure, "external validation measure")
    method = _choice(clustering, ClusteringMethod, "clustering algorithm")
    if clustering_args is not None and not isinstance(clustering_args, Mapping):
        raise TypeError("clustering_args must be a mapping or None")
    if clustering_args and {
        "measure",
        "clustering",
        "noise_policy",
        "average_method",
        "beta",
    }.intersection(clustering_args):
        raise ValueError("Pass score options separately from clustering_args")
    params = dict(measure=name, clustering=method, clustering_args=clustering_args)
    if method == "dbscan":
        params["noise_policy"] = (
            "exclude"
            if noise_policy is _DEFAULT
            else _choice(noise_policy, NoisePolicy, "noise_policy")
        )
    elif noise_policy is not _DEFAULT:
        raise ValueError("noise_policy applies only to dbscan")
    if name in ("ami", "nmi"):
        params["average_method"] = (
            "arithmetic"
            if average_method is _DEFAULT
            else _choice(average_method, AverageMethod, "average_method")
        )
    elif average_method is not _DEFAULT:
        raise ValueError("average_method applies only to ami and nmi")
    if name == "vmeasure":
        params["beta"] = (
            1.0 if beta is _DEFAULT else validate_positive_real(beta, "beta")
        )
    elif beta is not _DEFAULT:
        raise ValueError("beta applies only to vmeasure")
    return params


def _fit(emb, clustering, args):
    if clustering == "kmeans":
        return KMeans(**args).fit_predict(emb)
    model = DBSCAN(**args)
    if model.metric in ("euclidean", "l2") and not model.metric_params:
        eps = validate_positive_real(model.eps, "eps")
        # Tree and brute queries can both square the radius. Scale by an
        # exact power of two if that square would be extreme.
        if not 2.0**-450 <= eps <= 2.0**450:
            eps, exponent = frexp(eps)
            with np.errstate(over="ignore", under="ignore"):
                scaled = np.ldexp(emb.astype(float, copy=False), -exponent)
            if not np.all(np.isfinite(scaled)):
                # A single scale cannot represent every coordinate.
                model.set_params(algorithm="brute", metric=dist)
                return model.fit_predict(emb)
            emb = scaled
            model.set_params(eps=eps)
        # Avoid the squared-norm expansion used by Euclidean brute force.
        # Tree queries use differences. For explicit brute force, use SciPy's
        # direct squared differences with a squared radius in the same units.
        if model.algorithm == "auto":
            model.set_params(algorithm="kd_tree")
        elif model.algorithm == "brute":
            model.set_params(metric="sqeuclidean", eps=eps * eps)
            with config_context(enable_cython_pairwise_dist=False):
                return model.fit_predict(emb)
    return model.fit_predict(emb)


def _partition(emb, truth, method, options, cache):
    args = dict(options or {})
    if method == "kmeans":
        args.setdefault("n_clusters", int(np.unique(truth).size))
        args.setdefault("n_init", "auto")
        args.setdefault("random_state", 0)
    # Share simple specifications only within this embedding. Avoid comparing
    # arrays, mutable RNGs or arbitrary estimator callbacks by value.
    if cache is None or any(
        type(v) not in (str, int, float, bool, type(None)) for v in args.values()
    ):
        return _fit(emb, method, args), False
    key = method, frozenset((k, type(v), v) for k, v in args.items())
    reused = key in cache
    if not reused:
        cache[key] = _fit(emb, method, args)
    return cache[key], reused


def evaluate(
    emb,
    label,
    *,
    measure,
    clustering,
    clustering_args,
    noise_policy=None,
    average_method="arithmetic",
    beta=1.0,
    cache=None,
):
    """Evaluate validated options with a caller-owned per-projection fit cache."""
    emb = as_finite_2d(emb, "emb")
    label = validate_labels(label, len(emb), min_classes=2)
    predicted, reused = _partition(emb, label, clustering, clustering_args, cache)
    noise = predicted == -1
    noise_count = int(noise.sum())
    if noise_policy == "exclude":
        label = label[~noise]
        predicted = predicted[~noise]
        if not len(label):
            raise ValueError("DBSCAN noise exclusion retained no rows")
        if np.unique(label).size < 2:
            raise ValueError(
                "DBSCAN noise exclusion retained fewer than two reference classes"
            )
    score = score_partition(
        label.tolist(),
        predicted.tolist(),
        measure,
        average_method=average_method,
        beta=beta,
    )
    info = dict(
        total_rows=len(emb),
        noise_count=noise_count,
        retained_rows=len(label),
        retained_fraction=len(label) / len(emb),
        retained_classes=int(np.unique(label).size),
        fit_reused=reused,
    )
    return {f"{clustering}_{measure}": float(score)}, info


def measure(
    emb: npt.NDArray,
    label: npt.NDArray,
    measure: EVMMeasure | str = "arand",
    clustering: ClusteringMethod | str = "kmeans",
    clustering_args=None,
    *,
    noise_policy=_DEFAULT,
    average_method=_DEFAULT,
    beta=_DEFAULT,
    return_info: bool = False,
):
    """Compare fitted clusters to labels. Set return_info to also obtain retained-row counts."""
    params = resolve_options(
        measure, clustering, clustering_args, noise_policy, average_method, beta
    )
    scores, info = evaluate(emb, label, **params)
    return (scores, info) if return_info else scores
