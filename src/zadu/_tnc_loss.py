"""First-order T&C relaxation. Only the original order is cached."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from .backends import NumpyResourceProvider
from .kernels.ranking import RankStats, rank_queries, rank_rows
from .kernels.tnc import _distance_rows
from .measures.trustworthiness_continuity import _maximum
from .measures.utils.validation import validate_positive_real

DIRECTIONS = ("trustworthiness", "continuity", "mean")


@dataclass(frozen=True)
class _Target:
    penalty: np.ndarray
    neighbors: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray


def _target(runner, k, trust):
    cached = getattr(runner, "_tnc_target", None)
    if cached is not None and (not trust or cached.penalty.size):
        return cached
    x = runner.orig
    n = len(x)
    expected = runner._metrics[0].params["tie_method"] == "expected"
    # Paired T&C resources depend on Y. Reuse the evaluator's exact X
    # order instead, including complete ties across the kth boundary.
    if runner.geodesic:
        rows = (
            q.row
            for q in _distance_rows(
                x, NumpyResourceProvider.geodesic_distance_block, 64
            )
        )
    elif trust:
        # Use the same tiled Euclidean stream as exact T&C. Requesting the
        # complete row allows each projected candidate to incur a penalty.
        rows = (q.row for q in rank_queries(x, n - 1, 128, RankStats()))
    else:
        rows = rank_rows(x, k, 64)
    penalty = np.zeros((n, n)) if trust else np.empty((0, 0))
    neighbors, weights = [], []
    offsets = [0]
    ranks = np.arange(1, n)
    for i, row in enumerate(rows):
        if expected and row.tied.any():
            lo, hi = row.intervals()
            width = hi - lo + 1
            if trust:
                a = np.maximum(0, hi - k)
                b = np.maximum(0, lo - 1 - k)
                # Average positive excess over each full interval.
                penalty[i, row.indices] = (a * (a + 1) - b * (b + 1)) / (2 * width)
            count = hi[k - 1]
            weights.append(np.minimum(1.0, (k + 1 - lo[:count]) / width[:count]))
        else:
            if trust:
                penalty[i, row.indices] = np.maximum(0, ranks - k)
            count = k
            weights.append(np.ones(k))
        neighbors.append(row.indices[:count].copy())
        offsets.append(offsets[-1] + count)
    cached = _Target(
        penalty, np.concatenate(neighbors), np.array(offsets), np.concatenate(weights)
    )
    runner._tnc_target = cached
    return cached


@njit(cache=True)
def _sigmoid(t):
    e = np.exp(-abs(t))
    return (1.0 if t >= 0 else e) / (1.0 + e)


@njit(cache=True)
def _soft_top_k(z, odds, k, i, tau, fast, out):
    # The midpoint of ranks k and k+1 is the origin of the log odds. Safeguarded Newton
    # solves sum(out)=k. In a saturated gap the cutoff is nonunique in
    # machine precision and the active set is effectively fixed.
    n = len(z)
    lo, hi = -np.log(n) - 1.0, np.log(n) + 1.0
    t = 0.0
    for _ in range(90):
        mass, slope = 0.0, 0.0
        factor = np.exp(t)
        for j in range(n):
            if j == i:
                continue
            if fast:
                v = factor * odds[j]
                p = v / (1.0 + v)
            else:
                p = _sigmoid(t - z[j] / tau)
            out[j] = p
            mass += p
            slope += p * (1.0 - p)
        error = mass - k
        if abs(error) <= 2e-14 * max(1, k):
            return
        if error > 0:
            hi = t
        else:
            lo = t
        candidate = t - error / slope if slope > 0 else hi
        t = candidate if lo < candidate < hi else (hi + lo) / 2.0
    raise ArithmeticError("T&C soft top-k threshold did not converge")


@njit(cache=True)
def _trust(z, odds, i, k, tau, fast, penalty, grad):
    a = np.zeros(len(z))
    _soft_top_k(z, odds, k, i, tau, fast, a)
    value = a @ penalty
    w = a * (1.0 - a)
    slope = w.sum()
    if slope > 0:
        # Implicit derivative of the moving cutoff.
        grad[:] = w * ((w @ penalty) / slope - penalty) / tau
    return value


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _continuity(z, odds, i, k, tau, fast, ids, weights, grad):
    value = 0.0
    w = np.empty(len(z))
    for pos, j in enumerate(ids):
        # Include the 1/2 self comparison and subtract it below. Anchor
        # contribution is zero. Only original neighbors need soft ranks.
        rank = 0.0
        if fast:
            for other in range(len(z)):
                p = odds[other] / (odds[other] + odds[j])
                rank += p
                w[other] = p * (1.0 - p)
        else:
            for other in range(len(z)):
                p = _sigmoid((z[j] - z[other]) / tau) if other != i else 0.0
                rank += p
                w[other] = p * (1.0 - p)
        excess = rank + 0.5 - k
        if excess > 0:
            value += weights[pos] * excess
            w[j] = 0.0
            coeff = weights[pos] / tau
            grad[j] += coeff * w.sum()
            for other in range(len(z)):
                grad[other] -= coeff * w[other]
    return value


@njit(cache=True, nogil=True)
def _rows(y, k, tau, trust, cont, penalty, ids, offsets, weights, values, start, end):
    n, d = y.shape
    gradient = np.zeros_like(y)
    for i in range(start, end):
        distances = np.empty(n)
        for j in range(n):
            s = 0.0
            for axis in range(d):
                delta = y[i, axis] - y[j, axis]
                s += delta * delta
            distances[j] = np.sqrt(s)
        rms = np.sqrt((distances @ distances) / (n - 1))
        z = distances / rms
        # Including the zero anchor places neighbor k at zero-based k.
        shift = 0.0
        if trust:
            part = np.partition(z, k)
            shift = (part[k] + part[k + 1 :].min()) / 2.0
        centered = z - shift
        fast = np.abs(centered).max() < 300 * tau
        odds = np.exp(-centered / tau) if fast else np.zeros(n)
        odds[i] = 0.0
        grad = np.zeros(n)
        if trust:
            values[i, 0] = _trust(centered, odds, i, k, tau, fast, penalty[i], grad)
        if cont:
            a, b = offsets[i], offsets[i + 1]
            values[i, 1] = _continuity(
                z, odds, i, k, tau, fast, ids[a:b], weights[a:b], grad
            )
        # Backpropagate through row RMS and Euclidean lengths. Select
        # zero for the norm derivative at a coincident pair.
        radial = (grad @ z) / (n - 1)
        for j in range(n):
            if distances[j] > 0:
                coeff = (grad[j] - z[j] * radial) / rms / distances[j]
                for axis in range(d):
                    delta = coeff * (y[i, axis] - y[j, axis])
                    gradient[i, axis] += delta
                    gradient[j, axis] -= delta
    return gradient


def tnc_loss(runner, emb, objective, temperature, history=None):
    import torch

    from ._pair_loss import _projection_unit

    if objective is None:
        objective = "mean"
    if not isinstance(objective, str) or objective not in DIRECTIONS:
        raise ValueError(f"T&C objective must be one of {DIRECTIONS}")
    tau = validate_positive_real(
        0.05 if temperature is None else temperature, "temperature"
    )
    if tau < np.finfo(float).tiny:
        raise ValueError("temperature is too small for float64")
    k = runner._metrics[0].params["k"]
    n = len(emb)
    unit = _projection_unit(emb, "T&C")
    # Separate the device transfer from the cast. MPS does not support
    # a direct float64 conversion during the copy on some PyTorch builds.
    y = emb.detach().cpu().double().numpy()
    if unit < 1:
        y = np.where(y.max(axis=0) == y.min(axis=0), 0.0, y)
    y = np.ascontiguousarray(y / unit)
    values = np.zeros((n, 2))
    trust, cont = objective != "continuity", objective != "trustworthiness"

    target = _target(runner, k, trust)

    def block(bounds):
        return _rows(
            y,
            k,
            tau,
            trust,
            cont,
            target.penalty,
            target.neighbors,
            target.offsets,
            target.weights,
            values,
            *bounds,
        )

    workers = min(4, torch.get_num_threads(), max(1, n // 256))
    if workers == 1:
        gradient = block((0, n))
    else:
        bounds = [(i * n // workers, (i + 1) * n // workers) for i in range(workers)]
        with ThreadPoolExecutor(workers) as pool:
            gradient = sum(pool.map(block, bounds))
    denom = n * _maximum(n, k)
    losses = values.sum(axis=0) / denom
    if history is not None:
        for i, key in enumerate(DIRECTIONS[:2]):
            if objective in (key, "mean"):
                history.setdefault("soft_" + key, []).append(float(1.0 - losses[i]))
    count = int(trust) + int(cont)
    value = emb.new_tensor(losses.sum() / count)
    if not torch.isfinite(value):
        raise FloatingPointError("Nonfinite T&C loss")
    if not (torch.is_grad_enabled() and emb.requires_grad):
        return value
    grad = (
        torch.from_numpy(gradient / (denom * count) / unit)
        .to(dtype=emb.dtype)
        .to(emb.device)
    )
    if not torch.isfinite(grad).all():
        raise FloatingPointError("Nonfinite T&C gradient")

    class FirstOrder(torch.autograd.Function):
        @staticmethod
        def forward(ctx, points):
            ctx.save_for_backward(grad)
            return value

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, upstream):
            return upstream * ctx.saved_tensors[0]

    return FirstOrder.apply(emb)
