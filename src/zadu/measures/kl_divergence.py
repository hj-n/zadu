"""Forward KL in nats. The probability model is part of the metric."""

from enum import Enum

import numpy as np
import numpy.typing as npt

from ..engine.resources import KLGeometry
from ..kernels import dtm, kl
from .utils.validation import validate_pair, validate_positive_real


class _Default(Enum):
    OMITTED = "omitted"


_DEFAULT = _Default.OMITTED


def resolve_options(
    n, method="density", sigma=_DEFAULT, perplexity=_DEFAULT, scale=_DEFAULT
):
    if not isinstance(method, str):
        raise TypeError("KL method must be a string")
    if method == "density":
        if perplexity is not _DEFAULT or scale is not _DEFAULT:
            raise ValueError("Density KL accepts only sigma")
        return dict(
            method=method,
            sigma=0.1 if sigma is _DEFAULT else validate_positive_real(sigma, "sigma"),
        )
    if method not in ("sne", "tsne"):
        raise ValueError("KL method must be density, sne or tsne")
    if sigma is not _DEFAULT:
        raise ValueError("sigma is available only for density KL")
    k = (
        30.0
        if perplexity is _DEFAULT
        else validate_positive_real(perplexity, "perplexity")
    )
    if not 1 <= k <= n - 1:
        raise ValueError(
            f"perplexity must be in [1, {n-1}] and feasible for every input row"
        )
    params = dict(method=method, perplexity=k)
    if method == "tsne":
        if scale is _DEFAULT:
            scale = "none"
        if not isinstance(scale, str) or scale not in ("none", "optimal"):
            raise ValueError("t-SNE scale must be none or optimal")
        params["scale"] = scale
    elif scale is not _DEFAULT:
        raise ValueError("scale is available only for t-SNE")
    return params


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    sigma: float | _Default = _DEFAULT,
    distance_matrices: tuple | None = None,
    densities: tuple | None = None,
    *,
    method: str = "density",
    perplexity: float | _Default = _DEFAULT,
    scale: str | _Default = _DEFAULT,
    return_info: bool = False,
    conditional_probabilities: npt.NDArray | None = None,
    kl_output: KLGeometry | None = None,
) -> dict | tuple:
    """Compare the original and embedded distributions using natural logs.

    Moor et al. (2020) density masses with sigma=0.1 are the default.
    Hinton & Roweis (2002) SNE sums conditional losses. Van der Maaten &
    Hinton (2008) t-SNE compares symmetric joint masses. Both neighborhood
    methods default to perplexity 30. Only t-SNE accepts scale="optimal"
    to estimate the infimum over positive embedding scales.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    params = resolve_options(n, method, sigma, perplexity, scale)
    info = params.copy()
    if method == "density":
        if conditional_probabilities is not None or kl_output is not None:
            raise ValueError("Density KL does not use neighborhood caches")
        if any(not np.any(a != a[0]) for a in (orig, emb)):
            raise ValueError("Density KL requires a positive diameter in both spaces")
        p, q = dtm.density_pair(
            orig, emb, params["sigma"], distance_matrices, densities
        )
        value = kl.density(p, q)
    else:
        if densities is not None or distance_matrices is not None:
            raise ValueError(
                "Direct density and distance caches require method='density'"
            )
        p = conditional_probabilities
        if p is None:
            p = kl.conditional(orig, params["perplexity"])
        elif (
            not isinstance(p, np.ndarray)
            or p.shape != (n, n)
            or not np.isfinite(p).all()
            or p.min() < 0
            or np.any(p.diagonal())
            or np.any(np.abs(p.sum(1) - 1) > 1e-12)
        ):
            raise ValueError("Invalid input conditional probabilities")
        output = kl.geometry(emb) if kl_output is None else kl_output
        if not isinstance(output, KLGeometry) or output.distances.shape != (n, n):
            raise ValueError("Invalid KL output geometry")
        if method == "sne":
            value = kl.sne(p, output)
        else:
            value, details = kl.tsne(p, output, params["scale"])
            info.update(details)
    if not np.isfinite(value) or value < 0:
        raise ArithmeticError(
            "KL result is outside the finite nonnegative float64 range"
        )
    result = {"kl_divergence": float(value)}
    return (result, info) if return_info else result
