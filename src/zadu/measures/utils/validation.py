"""Shared validation helpers for metric inputs."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np
import numpy.typing as npt


def as_finite_2d(
    values: npt.ArrayLike,
    name: str,
    *,
    min_samples: int = 2,
) -> npt.NDArray:
    """Return *values* as a finite two-dimensional NumPy array."""

    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {array.shape}")
    if array.shape[0] < min_samples:
        raise ValueError(
            f"{name} must contain at least {min_samples} samples, "
            f"got {array.shape[0]}"
        )
    if array.shape[1] < 1:
        raise ValueError(f"{name} must contain at least one feature")
    try:
        finite = np.all(np.isfinite(array))
    except TypeError as exc:
        raise TypeError(f"{name} must contain numeric values") from exc
    if not finite:
        raise ValueError(f"{name} must contain only finite values")
    return array


def validate_pair(
    orig: npt.ArrayLike,
    emb: npt.ArrayLike,
    *,
    min_samples: int = 2,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Validate a high-dimensional/embedded data pair."""

    orig_array = as_finite_2d(orig, "orig", min_samples=min_samples)
    emb_array = as_finite_2d(emb, "emb", min_samples=min_samples)
    if orig_array.shape[0] != emb_array.shape[0]:
        raise ValueError(
            "orig and emb must have the same number of rows "
            f"(orig={orig_array.shape[0]}, emb={emb_array.shape[0]})"
        )
    return orig_array, emb_array


def validate_labels(
    label: npt.ArrayLike,
    n_samples: int,
    *,
    min_classes: int = 1,
) -> npt.NDArray:
    """Validate one label per sample and a minimum number of classes."""

    labels = np.asarray(label)
    if labels.ndim != 1:
        raise ValueError(f"label must be a 1D array, got shape {labels.shape}")
    if labels.shape[0] != n_samples:
        raise ValueError(
            "label must contain one value per sample "
            f"(labels={labels.shape[0]}, samples={n_samples})"
        )
    if np.issubdtype(labels.dtype, np.number) and not np.all(np.isfinite(labels)):
        raise ValueError("label must contain only finite values")
    try:
        class_count = np.unique(labels).size
    except TypeError as exc:
        raise TypeError("label values must be mutually comparable") from exc
    if class_count < min_classes:
        raise ValueError(
            f"At least {min_classes} distinct class labels are required, "
            f"got {class_count}"
        )
    return labels


def validate_neighbor_k(n_samples: int, k: int, *, name: str = "k") -> int:
    """Validate a conventional nearest-neighbor count."""

    if isinstance(k, bool) or not isinstance(k, Integral):
        raise TypeError(f"{name} must be int, got {type(k).__name__}")
    k_int = int(k)
    if k_int < 1 or k_int >= n_samples:
        raise ValueError(
            f"{name} must satisfy 1 <= {name} < n "
            f"(n={n_samples}), got {name}={k_int}"
        )
    return k_int


def validate_tnc_k(n_samples: int, k: int) -> int:
    k = validate_neighbor_k(n_samples, k)
    if k > n_samples - 2:
        raise ValueError(f"T&C requires 1 <= k <= n - 2 (n={n_samples}), got k={k}")
    return k


def validate_tnc_tie_method(method: str) -> None:
    if not isinstance(method, str):
        raise TypeError("tie_method must be a string")
    if method not in ("expected", "index"):
        raise ValueError('tie_method must be "expected" or "index"')


def validate_index_tie_method(tie_method: str, metric: str) -> None:
    if not isinstance(tie_method, str):
        raise TypeError("tie_method must be a string")
    if tie_method != "index":
        raise ValueError(f'{metric} requires tie_method="index"')


def validate_dsc_tie_method(tie_method: str) -> None:
    if not isinstance(tie_method, str):
        raise TypeError("tie_method must be a string")
    if tie_method not in ("strict", "first_label"):
        raise ValueError('DSC requires tie_method="strict" or "first_label"')


def validate_topo_ties(ties: str) -> None:
    if not isinstance(ties, str) or ties != "index":
        raise ValueError('Topographic Product requires ties="index"')


def validate_nm_ties(ties: str) -> None:
    if not isinstance(ties, str) or ties not in ("secondary", "primary"):
        raise ValueError("Non-Metric Stress ties must be 'secondary' or 'primary'")


def validate_nd_options(graph_mode: str, tie_method: str) -> None:
    validate_index_tie_method(tie_method, "ND")
    if not isinstance(graph_mode, str):
        raise TypeError("graph_mode must be a string")
    if graph_mode not in ("directed", "undirected"):
        raise ValueError('graph_mode must be "directed" or "undirected"')


def validate_mrre_options(tie_method: str, normalization: str) -> None:
    validate_index_tie_method(tie_method, "MRRE")
    if not isinstance(normalization, str):
        raise TypeError("normalization must be a string")
    if normalization not in ("theoretical", "paper"):
        raise ValueError('normalization must be "theoretical" or "paper"')


def validate_positive_real(value: Real, name: str) -> float:
    """Validate a finite, strictly positive scalar parameter."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return result


def require_nonzero_distances(distance_matrix: npt.NDArray, name: str) -> None:
    """Reject a distance matrix whose off-diagonal distances are all zero."""

    if float(np.max(distance_matrix)) <= 0:
        raise ValueError(f"{name} is undefined when all pairwise distances are zero")


def resolve_neighbor_k(n_samples: int, k: int | None, rule: str) -> int:
    """Resolve explicit automatic widths before any comparison or slicing."""
    if rule == "optional_neighbor" and k is None:
        k = math.isqrt(n_samples)
    elif rule == "full_neighbor" and k is None:
        k = n_samples - 1
    if rule == "procrustes":
        k = validate_neighbor_k(n_samples, k)
        if k < 2:
            raise ValueError("Procrustes requires 2 <= k < n")
        return k
    if rule == "tnc":
        return validate_tnc_k(n_samples, k)
    return validate_neighbor_k(n_samples, k)


def resolve_triplets(n_samples, count, sampling, scale, random_seed) -> int:
    if not isinstance(sampling, str) or not isinstance(scale, str):
        raise TypeError("CADI sampling and scale must be strings")
    if sampling not in ("uniform_triplets", "exact", "legacy"):
        raise ValueError("CADI sampling must be uniform_triplets, exact or legacy")
    if scale not in ("unit", "paper"):
        raise ValueError("CADI scale must be unit or paper")
    if sampling == "legacy" and scale != "unit":
        raise ValueError("CADI legacy sampling requires the unit scale")
    if isinstance(count, bool) or not isinstance(count, Integral):
        raise TypeError("n_triplets must be an integer")
    if count < 0:
        raise ValueError("n_triplets must be zero or greater")
    if sampling == "exact":
        if count or random_seed is not None:
            raise ValueError("CADI exact requires n_triplets=0 and random_seed=None")
        return 0
    if count > np.iinfo(np.int64).max:
        raise ValueError("n_triplets exceeds int64")
    return int(count) or n_samples * (10 if sampling == "legacy" else 40)


def positive_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return int(value)


def validate_snc_strategy(strategy: str) -> str:
    if not isinstance(strategy, str):
        raise TypeError("cluster_strategy must be a string")
    if strategy.endswith("-means"):
        prefix = strategy.removesuffix("-means")
        if not prefix.isdecimal() or int(prefix) < 1:
            raise ValueError(
                "Custom KMeans strategies must use a positive '<k>-means' prefix"
            )
    elif strategy not in {"hdbscan", "dbscan", "kmeans"}:
        raise ValueError(f"Unsupported clustering_strategy: {strategy}")
    return "hdbscan" if strategy == "dbscan" else strategy


def validate_snc_options(k, mode, tie_method):
    validate_index_tie_method(tie_method, "SnC")
    if k < 2:
        raise ValueError("SnC requires 2 <= k < n")
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    if mode not in ("theoretical", "paper", "legacy"):
        raise ValueError("SnC mode must be theoretical, paper or legacy")
