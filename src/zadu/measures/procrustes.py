"""Local Procrustes statistic (Goldberg and Ritov, 2009, equation 4)."""

from decimal import Decimal, localcontext

import numpy as np
import numpy.typing as npt

from zadu.engine.workspace import procrustes_workspace

from .utils import knn
from .utils.validation import (
    resolve_neighbor_k,
    validate_index_tie_method,
    validate_pair,
)
from .utils.vectorized import iter_row_blocks


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int = 20,
    knn_info: tuple | npt.NDArray | None = None,
    working_memory_bytes: int | None = None,
    *,
    tie_method: str = "index",
) -> dict:
    """Mean normalized squared residual for 2 <= k < n original neighbors.

    Use the original IDs in both spaces, breaking distance ties by row index.
    A cache may be an original neighbor table or an (original, embedded) pair.
    Only the original prefix is used. Allow reflections and translations, with
    no scale fit. Each original patch must have positive variance.
    """
    orig, emb = validate_pair(orig, emb)
    n, d = orig.shape
    e = emb.shape[1]
    k = resolve_neighbor_k(n, k, "procrustes")
    validate_index_tie_method(tie_method, "Procrustes")
    if e > d:
        raise ValueError(
            "Procrustes requires embedding dimension <= original dimension"
        )
    if any(a.dtype.kind not in "biuf" for a in (orig, emb)):
        raise TypeError("Procrustes requires real coordinates")

    if knn_info is None:
        indices = knn.knn(orig, k)
    else:
        if isinstance(knn_info, tuple):
            if len(knn_info) != 2:
                raise ValueError("Expected an (original, embedded) pair of ID tables")
            knn_info = knn_info[0]
        indices = knn.checked_prefix(knn_info, n, k, points=orig)

    workspace = procrustes_workspace(n, d, e, k, max(orig.itemsize, emb.itemsize))
    budget = workspace.block_bytes(working_memory_bytes)
    with localcontext() as ctx:
        # Keep high-energy terms unrounded until the final division.
        ctx.prec = 70
        total = Decimal(0)
        for block in iter_row_blocks(
            n, workspace.bytes_per_row, max_block_bytes=budget
        ):
            total += sum(_block_scores(orig, emb, indices[block]))
        score = float(total / n)
    if not np.isfinite(score):
        raise OverflowError("Procrustes score exceeds float64 range")
    return {"procrustes": score}


def _shift(points):
    # Subtract large integer offsets before converting to binary64.
    if points.dtype.kind in "iu" and points.itemsize == 8:
        shifted = np.empty(points.shape, dtype=np.float64)
        for i, patch in enumerate(points):
            integers = patch.astype(object)
            shifted[i] = integers - integers[:1]
        return shifted
    elif points.dtype.itemsize <= 8:
        points = points.astype(np.float64, copy=False)
    return np.asarray(points - points[:, :1], dtype=np.float64)


def _block_scores(orig, emb, indices):
    p, q = orig[indices], emb[indices]
    if np.any(np.all(p == p[:, :1], axis=(1, 2))):
        raise ValueError(
            "Procrustes is undefined for an original-space neighborhood with zero variance"
        )
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        a, b = _shift(p), _shift(q)
        # One common scale cancels from the ratio. Shift before centering to
        # retain small differences even when the centroid is unrepresentable.
        scale = np.maximum(abs(a).max((1, 2)), abs(b).max((1, 2)))[:, None, None]
        for patch in (a, b):
            patch /= scale
            patch -= patch.mean(axis=1, keepdims=True)
        ex, ey = ((patch * patch).sum((1, 2)) for patch in (a, b))
        # A large energy ratio amplifies roundoff in the absolute residual.
        # Leave headroom for the SVD and both reductions at 1e-12 tolerance.
        hard = (ex == 0) | ~np.isfinite(ex + ey) | (ey > 32 * ex)
    soft = ~hard
    scores = [None] * len(p)
    if soft.any():
        x, y = a[soft], b[soft]
        u, _, vt = np.linalg.svd(x.transpose(0, 2, 1) @ y, full_matrices=False)
        # Form the residual directly to avoid subtracting nearly equal norms.
        residual = x - y @ (u @ vt).transpose(0, 2, 1)
        values = (residual * residual).sum((1, 2)) / ex[soft]
        for i, v in zip(np.flatnonzero(soft), values, strict=True):
            scores[i] = Decimal.from_float(float(v))
    for i in np.flatnonzero(hard):
        scores[i] = _precise_score(p[i], q[i])
    return scores


def _center(column):
    if column.dtype.kind in "biu":
        values = [Decimal(int(t)) for t in column]
    elif column.itemsize > 8:
        values = [
            Decimal(a) / Decimal(b)
            for a, b in map(lambda t: t.as_integer_ratio(), column)
        ]
    else:
        values = [Decimal.from_float(float(t)) for t in column]
    offsets = [t - values[0] for t in values]
    mean = sum(offsets) / len(column)
    return [t - mean for t in offsets]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _precise_score(p, q):
    """Use the nuclear norm identity when binary64 loses absolute accuracy."""
    y = [_center(c) for c in q.T]
    ey = sum(_dot(v, v) for v in y)
    ex = Decimal(0)
    cross = [[] for _ in y]
    for column in p.T:
        x = _center(column)
        ex += _dot(x, x)
        for v, z in zip(y, cross, strict=True):
            z.append(_dot(x, v))
    # Extreme coordinate differences can overflow even for congruent
    # patches. Their true squared residual is necessarily nonnegative.
    return max(Decimal(0), ex + ey - 2 * _nuclear_norm(cross)) / ex


def _nuclear_norm(columns):
    """One-sided Jacobi SVD. Orthogonalize columns, then sum their lengths."""
    for _ in range(45):
        changed = False
        for i in range(len(columns)):
            for j in range(i):
                a, b = columns[i], columns[j]
                u, v, w = _dot(a, a), _dot(b, b), _dot(a, b)
                if abs(w) <= Decimal("1e-58") * (u + v):
                    continue
                tau = (v - u) / (2 * w)
                t = (1 if tau >= 0 else -1) / (abs(tau) + (1 + tau * tau).sqrt())
                c = 1 / (1 + t * t).sqrt()
                s = c * t
                columns[i] = [c * x - s * y for x, y in zip(a, b, strict=True)]
                columns[j] = [s * x + c * y for x, y in zip(a, b, strict=True)]
                changed = True
        if not changed:
            return sum(_dot(a, a).sqrt() for a in columns)
    raise ArithmeticError("Procrustes Jacobi iteration did not converge")
