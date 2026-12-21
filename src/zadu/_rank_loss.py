"""First-order T&C, CA-T&C, MRRE, LCMC, NH and ND relaxations. Labels are call-local."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from .backends import NumpyResourceProvider
from .kernels.ranking import RankStats, rank_queries, rank_rows
from .kernels.tnc import _distance_rows
from .measures.mean_relative_rank_error import _divisor
from .measures.trustworthiness_continuity import _maximum
from .measures.utils.validation import validate_labels, validate_positive_real

MRRE_DIRECTIONS = ("false", "missing", "mean")
TNC_DIRECTIONS = ("trustworthiness", "continuity", "mean")


@dataclass(frozen=True)
class _Target:
    divisor: float
    penalty: np.ndarray
    neighbors: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    classes: np.ndarray | None = None
    constant_hit: float | None = None


def rank_labels(emb, label, *, class_aware):
    """Validate labels per call, independent of the cached original ranks."""
    import torch

    if label is None:
        raise ValueError(
            "label is required for CA-T&C"
            if class_aware
            else "label is required for NH"
        )
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    labels = validate_labels(label, len(emb), min_classes=2 if class_aware else 1)
    _, classes, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return classes.reshape(-1), counts


def prepare_nh(emb, label, k):
    """Encode fixed labels once per optimization, without building an X graph."""
    n = len(emb)
    classes, counts = rank_labels(emb, label, class_aware=False)
    constant = None
    if len(counts) in (1, n) or k == n - 1:
        constant = float(counts @ (counts - 1)) / (n * (n - 1))
    empty = np.empty(0, dtype=np.intp)
    return _Target(k, np.empty((0, 0)), empty, empty, np.empty(0), classes, constant)


def _target(runner, k, full, metric):
    cached = getattr(runner, "_rank_target", None)
    if cached is not None and (not full or cached.penalty.size):
        return cached
    x = runner.orig
    n = len(x)
    params = runner._metrics[0].params
    expected = params["tie_method"] == "expected"
    mrre = metric == "mrre"
    if metric == "lcmc":
        divisor = k
    elif mrre:
        num, den = _divisor(n, k, params["normalization"])
        divisor = num / den
    else:
        divisor = _maximum(n, k)
    # Paired rank resources depend on Y. Reuse the evaluator's exact X
    # order instead, including complete ties across the kth boundary.
    if runner.geodesic:
        rows = (
            q.row
            for q in _distance_rows(
                x, NumpyResourceProvider.geodesic_distance_block, 64
            )
        )
    elif full:
        # Use the same tiled Euclidean stream as exact T&C. Requesting the
        # complete row allows each projected candidate to incur a penalty.
        rows = (q.row for q in rank_queries(x, n - 1, 128, RankStats()))
    else:
        rows = rank_rows(x, k, 64)
    penalty = np.zeros((n, n)) if full else np.empty((0, 0))
    neighbors, weights = [], []
    offsets = [0]
    ranks = np.arange(1, n)
    for i, row in enumerate(rows):
        if expected and row.tied.any():
            lo, hi = row.intervals()
            width = hi - lo + 1
            if full:
                a = np.maximum(0, hi - k)
                b = np.maximum(0, lo - 1 - k)
                # Average positive excess over each full interval.
                penalty[i, row.indices] = (a * (a + 1) - b * (b + 1)) / (2 * width)
            count = hi[k - 1]
            weights.append(np.minimum(1.0, (k + 1 - lo[:count]) / width[:count]))
        else:
            if full:
                penalty[i, row.indices] = ranks if mrre else np.maximum(0, ranks - k)
            count = k
            weights.append(np.ones(k))
        neighbors.append(row.indices[:count].copy())
        offsets.append(offsets[-1] + count)
    cached = _Target(
        divisor,
        penalty,
        np.concatenate(neighbors),
        np.array(offsets),
        np.concatenate(weights),
    )
    runner._rank_target = cached
    return cached


@njit(cache=True)
def _sigmoid(t):
    e = np.exp(-abs(t))
    return (1.0 if t >= 0 else e) / (1.0 + e)


@njit(cache=True)
def _solve_threshold(z, odds, k, i, tau, fast, out, offset, compensated):
    # The midpoint of ranks k and k+1 is the origin of the log odds. Safeguarded Newton
    # solves sum(out)=k. In a saturated gap the cutoff is nonunique in
    # machine precision and the active set is effectively fixed.
    n = len(z)
    lo, hi = -np.log(n) - 1.0, np.log(n) + 1.0
    t = 0.0
    for _ in range(90):
        mass, slope = 0.0, 0.0
        factor = np.exp(t + offset)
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
        if compensated:
            # Very long tie groups can accumulate enough summation error
            # to straddle the stopping tolerance at adjacent thresholds.
            mass = correction = 0.0
            for j in range(n):
                if j != i:
                    adjusted = out[j] - correction
                    updated = mass + adjusted
                    correction = (updated - mass) - adjusted
                    mass = updated
        error = mass - k
        if abs(error) <= 2e-14 * max(1, k):
            return True
        if error > 0:
            hi = t
        else:
            lo = t
        candidate = t - error / slope if slope > 0 else hi
        t = candidate if lo < candidate < hi else (hi + lo) / 2.0
    return False


@njit(cache=True)
def _soft_top_k(z, odds, k, i, tau, fast, out, offset=0.0):
    if _solve_threshold(z, odds, k, i, tau, fast, out, offset, False):
        return
    if not _solve_threshold(z, odds, k, i, tau, fast, out, offset, True):
        raise ArithmeticError("Soft top-k threshold did not converge")


@njit(cache=True)
def _weighted_top_k(z, odds, i, k, tau, fast, penalty, grad):
    a = np.zeros(len(z))
    _soft_top_k(z, odds, k, i, tau, fast, a)
    _top_k_gradient(a, penalty, tau, grad)
    return a @ penalty


@njit(cache=True)
def _top_k_gradient(a, penalty, tau, grad):
    w = a * (1.0 - a)
    slope = w.sum()
    if slope > 0:
        # Implicit derivative of the moving cutoff.
        grad[:] = w * ((w @ penalty) / slope - penalty) / tau


@njit(cache=True)
def _false(z, odds, i, k, tau, fast, ranks, grad):
    # A_r is soft membership in the first r slots. Process the slots
    # sequentially, with O(n) scratch even for a complete ranking.
    n = len(z)
    part = np.partition(z, min(k + 1, n - 1))
    first = np.sort(part[: min(k + 2, n)])
    previous = np.zeros(n)
    current = np.zeros(n)
    value = 0.0
    for r in range(1, k + 1):
        if r == n - 1:
            current[:] = 1.0
            current[i] = 0.0
        else:
            mid = (first[r] + first[r + 1]) / 2.0
            if fast:
                _soft_top_k(z, odds, r, i, tau, True, current, mid / tau)
            else:
                _soft_top_k(z - mid, odds, r, i, tau, False, current)
        # Sum the value with nonnegative position weights. For the
        # derivative, collect A_r's coefficients in slots r and r+1.
        cost = np.abs(ranks - r) / r
        value += (current - previous) @ cost
        if r < k:
            cost -= np.abs(ranks - (r + 1)) / (r + 1)
        w = current * (1.0 - current)
        slope = w.sum()
        if slope > 0:
            grad += w * ((w @ cost) / slope - cost) / tau
        previous, current = current, previous
    return value


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _original_neighbors(z, odds, i, k, tau, fast, ids, weights, grad, mrre):
    value = 0.0
    w = np.empty(len(z))
    for pos, j in enumerate(ids):
        if not mrre and weights[pos] == 0:
            continue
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
        if mrre:
            # Original neighbors are stored in index-resolved rank order.
            r = pos + 1
            delta = rank + 0.5 - r
            value += abs(delta) / r
            coeff = np.sign(delta) / r / tau
        else:
            excess = rank + 0.5 - k
            if excess <= 0:
                continue
            value += weights[pos] * excess
            coeff = weights[pos] / tau
        if coeff != 0:
            w[j] = 0.0
            grad[j] += coeff * w.sum()
            for other in range(len(z)):
                grad[other] -= coeff * w[other]
    return value


@njit(cache=True)
def _accumulate_distances(y, i, distances, rms, z, grad, gradient):
    # Backpropagate through row RMS and Euclidean lengths. Select
    # zero for the norm derivative at a coincident pair.
    radial = (grad @ z) / (len(y) - 1)
    for j in range(len(y)):
        if distances[j] > 0:
            coeff = (grad[j] - z[j] * radial) / rms / distances[j]
            for axis in range(y.shape[1]):
                delta = coeff * (y[i, axis] - y[j, axis])
                gradient[i, axis] += delta
                gradient[j, axis] -= delta


@njit(cache=True, nogil=True)
def _rows(
    y,
    k,
    tau,
    projected,
    original,
    mrre,
    lcmc,
    penalty,
    ids,
    offsets,
    weights,
    classes,
    ca_classes,
    values,
    start,
    end,
):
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
        if projected and not mrre:
            part = np.partition(z, k)
            shift = (part[k] + part[k + 1 :].min()) / 2.0
        centered = z - shift
        fast = np.abs(centered).max() < 300 * tau
        odds = np.exp(-centered / tau) if fast else np.zeros(n)
        odds[i] = 0.0
        grad = np.zeros(n)
        if projected:
            if mrre:
                values[i, 0] = _false(z, odds, i, k, tau, fast, penalty[i], grad)
            else:
                if ca_classes is not None:
                    # Use every distance for the cutoff. Only cross-class
                    # gains incur the original rank excess.
                    cost = penalty[i] * (ca_classes != ca_classes[i])
                elif classes is not None:
                    # Stream one row of label mismatches. Self has zero mass.
                    cost = np.empty(n)
                    for j in range(n):
                        cost[j] = 1.0 if classes[i] != classes[j] else 0.0
                elif lcmc:
                    # Total membership is k. Mass outside the fixed X
                    # neighborhood equals missing mass inside it. Stream
                    # this binary cost instead of caching an n by n mask.
                    cost = np.ones(n)
                    cost[i] = 0.0
                    for pos in range(offsets[i], offsets[i + 1]):
                        cost[ids[pos]] = 0.0
                else:
                    cost = penalty[i]
                values[i, 0] = _weighted_top_k(
                    centered, odds, i, k, tau, fast, cost, grad
                )
        if original:
            a, b = offsets[i], offsets[i + 1]
            selected = weights[a:b]
            if ca_classes is not None:
                # The rank of a same-class neighbor still counts all classes.
                selected = selected * (ca_classes[ids[a:b]] == ca_classes[i])
            values[i, 1] = _original_neighbors(
                z, odds, i, k, tau, fast, ids[a:b], selected, grad, mrre
            )
        _accumulate_distances(y, i, distances, rms, z, grad, gradient)
    return gradient


def rank_loss(
    runner,
    emb,
    objective,
    temperature,
    history=None,
    *,
    nh_target=None,
    ca_classes=None,
):
    import torch

    from ._pair_loss import _projection_unit

    metric = runner._definitions[0].alias
    mrre = metric == "mrre"
    lcmc = metric == "lcmc"
    nh = metric == "nh"
    nd = metric == "nd"
    name = {
        "tnc": "T&C",
        "ca_tnc": "CA-T&C",
        "mrre": "MRRE",
        "lcmc": "LCMC",
        "nh": "NH",
        "nd": "ND",
    }[metric]
    if lcmc or nh or nd:
        projected, original = True, False
    else:
        directions = MRRE_DIRECTIONS if mrre else TNC_DIRECTIONS
        if objective is None:
            objective = "mean"
        if not isinstance(objective, str) or objective not in directions:
            raise ValueError(f"{name} objective must be one of {directions}")
        projected, original = objective != directions[1], objective != directions[0]
    tau = validate_positive_real(
        0.05 if temperature is None else temperature, "temperature"
    )
    if tau < np.finfo(float).tiny:
        raise ValueError("temperature is too small for float64")
    k = runner._metrics[0].params["k"]
    n = len(emb)
    if nh and nh_target.constant_hit is not None:
        hit = nh_target.constant_hit
        if history is not None:
            history.setdefault("soft_neighborhood_hit", []).append(hit)
        return emb[0, 0] * 0.0 + (1.0 - hit)
    if (lcmc or nd) and k == n - 1:
        if history is not None:
            history.setdefault(
                "soft_neighbor_dissimilarity" if nd else "soft_lcmc", []
            ).append(0.0)
        return emb[0, 0] * 0.0
    if mrre and n == 2:
        if history is not None:
            for key in directions[:2]:
                if objective in (key, "mean"):
                    history.setdefault("soft_mrre_" + key, []).append(1.0)
        return emb[0, 0] * 0.0
    unit = _projection_unit(emb, name)
    # Separate the device transfer from the cast. MPS does not support
    # a direct float64 conversion during the copy on some PyTorch builds.
    y = emb.detach().cpu().double().numpy()
    if unit < 1:
        y = np.where(y.max(axis=0) == y.min(axis=0), 0.0, y)
    y = np.ascontiguousarray(y / unit)
    workers = min(4, torch.get_num_threads(), max(1, n // 256))
    if nd:
        from ._nd_loss import nd_value_gradient

        loss, gradient = nd_value_gradient(
            runner, y, k, tau, workers, torch.is_grad_enabled() and emb.requires_grad
        )
        if history is not None:
            history.setdefault("soft_neighbor_dissimilarity", []).append(
                float(np.sqrt(loss))
            )
        return _first_order(emb, name, loss, gradient / unit)
    values = np.zeros((n, 2))
    target = nh_target if nh else _target(runner, k, projected and not lcmc, metric)

    def block(bounds):
        return _rows(
            y,
            k,
            tau,
            projected,
            original,
            mrre,
            lcmc,
            target.penalty,
            target.neighbors,
            target.offsets,
            target.weights,
            target.classes,
            ca_classes,
            values,
            *bounds,
        )

    if workers == 1:
        gradient = block((0, n))
    else:
        bounds = [(i * n // workers, (i + 1) * n // workers) for i in range(workers)]
        with ThreadPoolExecutor(workers) as pool:
            gradient = sum(pool.map(block, bounds))
    denom = n * target.divisor
    losses = values.sum(axis=0) / denom
    if history is not None and nh:
        history.setdefault("soft_neighborhood_hit", []).append(float(1.0 - losses[0]))
    elif history is not None and lcmc:
        history.setdefault("soft_lcmc", []).append(float(1.0 - k / (n - 1) - losses[0]))
    elif history is not None:
        prefix = (
            "soft_mrre_" if mrre else "soft_ca_" if ca_classes is not None else "soft_"
        )
        for i, key in enumerate(directions[:2]):
            if objective in (key, "mean"):
                history.setdefault(prefix + key, []).append(float(1.0 - losses[i]))
    count = int(projected) + int(original)
    return _first_order(
        emb, name, losses.sum() / count, gradient / (denom * count) / unit
    )


def _first_order(emb, name, loss, gradient):
    import torch

    value = emb.new_tensor(loss)
    if not torch.isfinite(value):
        raise FloatingPointError(f"Nonfinite {name} loss")
    if not (torch.is_grad_enabled() and emb.requires_grad):
        return value
    grad = torch.from_numpy(gradient).to(dtype=emb.dtype).to(emb.device)
    if not torch.isfinite(grad).all():
        raise FloatingPointError(f"Nonfinite {name} gradient")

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
