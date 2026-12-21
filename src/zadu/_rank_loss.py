"""First-order T&C, CA-T&C, MRRE, LCMC, NH and ND relaxations. Labels are call-local."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from ._pair_cpu import cpu_pool, row_blocks
from ._training_labels import partition as label_partition
from .backends import NumpyResourceProvider
from .engine.resources import Space
from .kernels.ranking import RankStats, rank_queries, rank_rows
from .kernels.tnc import _distance_rows
from .measures.mean_relative_rank_error import _divisor
from .measures.trustworthiness_continuity import _maximum
from .measures.utils.validation import validate_positive_real

MRRE_DIRECTIONS = ("false", "missing", "mean")
TNC_DIRECTIONS = ("trustworthiness", "continuity", "mean")


@dataclass(frozen=True)
class _Target:
    divisor: float
    penalty: np.ndarray
    boundary: np.ndarray
    neighbors: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    classes: np.ndarray | None = None
    constant_hit: float | None = None


def rank_labels(emb, label, *, class_aware, runner=None):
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
    _, _, classes, counts = label_partition(
        label, len(emb), 2 if class_aware else 1, runner
    )
    return classes.reshape(-1), counts


def prepare_nh(emb, label, k, runner=None):
    """Encode fixed labels once per optimization, without building an X graph."""
    n = len(emb)
    classes, counts = rank_labels(emb, label, class_aware=False, runner=runner)
    constant = None
    if len(counts) in (1, n) or k == n - 1:
        constant = float(counts @ (counts - 1)) / (n * (n - 1))
    empty = np.empty(0, dtype=np.intp)
    return _Target(
        k,
        np.empty((0, 0), dtype=np.uint16),
        np.empty(0),
        empty,
        empty,
        np.empty(0),
        classes,
        constant,
    )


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
    dtype = np.uint16 if n <= 32768 else np.uint32
    # An index-resolved prefix suffices for LCMC and one-sided missing
    # objectives. Expected ties need the complete kth interval instead.
    cache = runner._resource_cache
    if not full and not expected and cache.provider.name == "numpy":
        ids = cache.neighbor_indices(Space.ORIGINAL)
        if ids is not None and ids.shape[1] >= k:
            cached = _Target(
                divisor,
                np.empty((0, 0), dtype=dtype),
                np.empty(0),
                np.ascontiguousarray(ids[:, :k], dtype=np.intp).ravel(),
                np.arange(n + 1) * k,
                np.ones(n * k),
            )
            runner._rank_target = cached
            return cached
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
    # MRRE stores integer ranks. For T&C store twice each expected
    # excess. Entirely outside k, the doubled mean is lo + hi - 2*k
    # and is at least 2. Code 1 denotes the one possible straddling
    # interval per row, whose exact mean is kept separately in float64.
    penalty = np.zeros((n, n) if full else (0, 0), dtype=dtype)
    boundary = np.zeros(n) if full else np.empty(0)
    neighbors, weights = [], []
    offsets = [0]
    ranks = np.arange(1, n)
    if not mrre:
        ranks = 2 * np.maximum(0, ranks - k)
    for i, row in enumerate(rows):
        if expected and row.tied.any():
            lo, hi = row.intervals()
            width = hi - lo + 1
            if full:
                codes = np.where(lo > k, lo + hi - 2 * k, 0)
                excess = hi[k - 1] - k
                if excess > 0:
                    codes[lo[k - 1] - 1 : hi[k - 1]] = 1
                    boundary[i] = excess * (excess + 1) / (2 * width[k - 1])
                penalty[i, row.indices] = codes
            count = hi[k - 1]
            weights.append(np.minimum(1.0, (k + 1 - lo[:count]) / width[:count]))
        else:
            if full:
                penalty[i, row.indices] = ranks
            count = k
            weights.append(np.ones(k))
        neighbors.append(row.indices[:count].copy())
        offsets.append(offsets[-1] + count)
    cached = _Target(
        divisor,
        penalty,
        boundary,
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
    # Callers may reuse the output from a different anchor.
    out[i] = 0.0
    if _solve_threshold(z, odds, k, i, tau, fast, out, offset, False):
        return
    if not _solve_threshold(z, odds, k, i, tau, fast, out, offset, True):
        raise ArithmeticError("Soft top-k threshold did not converge")


@njit(cache=True)
def _top_k_gradient(a, penalty, tau, grad):
    w = a * (1.0 - a)
    slope = w.sum()
    if slope > 0:
        # Implicit derivative of the moving cutoff.
        grad[:] = w * ((w @ penalty) / slope - penalty) / tau


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _membership(odds, factor, out):
    # The anchor has zero odds. A branch-free inner loop allows SIMD.
    mass = slope = moment = 0.0
    for j in range(len(odds)):
        x = factor * odds[j]
        p = x / (1.0 + x)
        out[j] = p
        w = p * (1.0 - p)
        mass += p
        slope += w
        moment += p * w
    return mass, slope, moment


@njit(cache=True)
def _advance(factor, error, slope, moment):
    # For a relative change d in factor, each membership changes by
    # d*p*(1-p)/(1+d*p). Halley's step matches the first two derivatives
    # of their sum. Keep log-Newton as a safeguard outside the local region.
    denominator = slope * slope - error * moment
    if denominator > 0:
        ratio = 1.0 + error * slope / denominator
        if 0.1 <= ratio <= 10.0:
            return factor * ratio
    return 0.0


@njit(cache=True)
def _cutoff(odds, r, factor, out):
    """Solve the current mass and extrapolate the next MRRE slot."""
    for _ in range(10):
        mass, slope, moment = _membership(odds, factor, out)
        if slope < 1e-6 * r:
            break
        error = r - mass
        if abs(error) <= 2e-14 * r:
            guess = _advance(factor, error + 1.0, slope, moment)
            if guess > 0:
                return guess
            return factor * np.exp(min(4.0, np.log1p(1.0 / r) * mass / slope))
        guess = _advance(factor, error, slope, moment)
        if guess > 0:
            factor = guess
        else:
            step = np.log(r / mass) * mass / slope
            if abs(step) > 20.0:
                break
            factor *= np.exp(step)
    return 0.0


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _weighted_gradient(a, cost, tau, grad):
    loss = slope = dot = 0.0
    for j in range(len(a)):
        w = a[j] * (1.0 - a[j])
        loss += a[j] * cost[j]
        slope += w
        dot += w * cost[j]
    if slope > 0:
        average = dot / slope
        for j in range(len(a)):
            grad[j] = a[j] * (1.0 - a[j]) * (average - cost[j]) / tau
    return loss


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _slot(current, previous, ranks, r, k, tau, grad, cost, odds=None, factor=0.0):
    # The value uses successive memberships. The derivative groups both
    # appearances of A_r, with coefficient c(r) - c(r+1) except at k.
    value = slope = dot = mass = moment = 0.0
    inv = 1.0 / r
    diff = inv / (r + 1)
    for j in range(len(current)):
        if odds is not None:
            x = factor * odds[j]
            current[j] = x / (1.0 + x)
        rank = float(ranks[j])
        c = abs(rank - r) * inv
        value += (current[j] - previous[j]) * c
        if r < k:
            # Integer rank is on one side of the consecutive slots.
            c = (-rank if rank <= r else rank) * diff
        w = current[j] * (1.0 - current[j])
        cost[j] = c
        slope += w
        dot += w * c
        if odds is not None:
            mass += current[j]
            moment += w * current[j]
    guess = 0.0
    if odds is not None:
        # Validate the guess while accumulating slot statistics. No
        # gradient is written until the full mass passes the usual test.
        if slope < 1e-6 * r or abs(r - mass) > 2e-14 * r:
            return 0.0, 0.0
        guess = _advance(factor, r - mass + 1.0, slope, moment)
        if not guess > 0:
            return 0.0, 0.0
    if slope > 0:
        average = dot / slope
        inverse_tau = 1.0 / tau
        for j in range(len(current)):
            grad[j] += (
                current[j] * (1.0 - current[j]) * (average - cost[j]) * inverse_tau
            )
    return value, guess


@njit(cache=True)
def _split_odds(odds, limit, active):
    count = 0
    s1 = s2 = s3 = s4 = s5 = 0.0
    for v in odds:
        if v > limit:
            active[count] = v
            count += 1
        else:
            t = v / limit
            t2 = t * t
            s1 += t
            s2 += t2
            s3 += t2 * t
            s4 += t2 * t2
            s5 += t2 * t2 * t
    return count, (s1, s2, s3, s4, s5)


@njit(cache=True)
def _seed(active, limit, sums, r, factor, scratch):
    # Approximate ONLY the initial guess. For small x, x/(1+x)
    # has alternating polynomial terms. Its logarithmic derivative
    # multiplies term j by j. The final solve always uses every point.
    for _ in range(3):
        t = factor * limit
        if t > 0.002:
            break
        m, s, h = _membership(active, factor, scratch)
        power = t
        for j in range(1, 6):
            term = power * sums[j - 1]
            m += term
            s += j * term
            h -= (j * (j - 1) / 2) * term
            power *= -t
        if s < 1e-6 * r or abs(m - r) <= 1e-14 * r:
            break
        guess = _advance(factor, r - m, s, h)
        if not guess > 0:
            break
        factor = guess
    return factor


@njit(cache=True)
def _false(z, odds, i, k, tau, fast, ranks, grad, previous, current, cost, active):
    n = len(z)
    previous.fill(0.0)
    factor = 1.0 / odds.sum() if fast else 0.0
    count = n
    limit = 0.0
    sums = (0.0, 0.0, 0.0, 0.0, 0.0)
    if fast and n >= 256 and k >= 4:
        limit = 0.0002 / (factor * k)
        count, sums = _split_odds(odds, limit, active)
    first = np.empty(0)
    value = 0.0
    for r in range(1, k + 1):
        if r == n - 1:
            current.fill(1.0)
            current[i] = 0.0
        else:
            if factor > 0:
                if count * 2 < n:
                    factor = _seed(active[:count], limit, sums, r, factor, cost)
                    result, guess = _slot(
                        current, previous, ranks, r, k, tau, grad, cost, odds, factor
                    )
                    if guess > 0:
                        value += result
                        factor = guess
                        previous, current = current, previous
                        continue
                factor = _cutoff(odds, r, factor, current)
            if factor == 0:
                # Only cold or difficult rows need a sorted prefix.
                if not len(first):
                    part = np.partition(z, min(k + 1, n - 1))
                    first = np.sort(part[: min(k + 2, n)])
                mid = (first[r] + first[r + 1]) / 2.0
                if fast:
                    _soft_top_k(z, odds, r, i, tau, True, current, mid / tau)
                else:
                    _soft_top_k(z - mid, odds, r, i, tau, False, current)
        value += _slot(current, previous, ranks, r, k, tau, grad, cost)[0]
        previous, current = current, previous
    return value


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _original_neighbors(
    z, odds, i, k, tau, fast, ids, weights, grad, mrre, w, ca_classes
):
    value = 0.0
    for pos, j in enumerate(ids):
        # Only same-class neighbors contribute, but their ranks include all classes.
        if ca_classes is not None and ca_classes[j] != ca_classes[i]:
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
            slope = 0.0
            for other in range(len(z)):
                slope += w[other]
                grad[other] -= coeff * w[other]
            grad[j] += coeff * slope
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


@njit(cache=True, fastmath={"reassoc"}, error_model="numpy")
def _backprop_2d(y, i, distances, rms, z, grad, gradient):
    radial = (grad @ z) / (len(y) - 1)
    gx = gy = 0.0
    x, y0 = y[i, 0], y[i, 1]
    for j in range(len(y)):
        d = distances[j]
        coeff = (grad[j] - z[j] * radial) / rms / d if d > 0 else 0.0
        dx = coeff * (x - y[j, 0])
        dy = coeff * (y0 - y[j, 1])
        gx += dx
        gy += dy
        gradient[j, 0] -= dx
        gradient[j, 1] -= dy
    gradient[i, 0] += gx
    gradient[i, 1] += gy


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
    boundary,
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
    # Scratch belongs to this worker and is reused for every anchor.
    distances = np.empty(n)
    z = np.empty(n)
    odds = np.empty(n)
    grad = np.empty(n)
    current = np.empty(n)
    previous = np.empty(n)
    active = np.empty(n if mrre and projected else 0)
    scratch = np.empty(n)
    for i in range(start, end):
        if d == 2:
            for j in range(n):
                dx = y[i, 0] - y[j, 0]
                dy = y[i, 1] - y[j, 1]
                distances[j] = np.sqrt(dx * dx + dy * dy)
        else:
            for j in range(n):
                s = 0.0
                for axis in range(d):
                    delta = y[i, axis] - y[j, axis]
                    s += delta * delta
                distances[j] = np.sqrt(s)
        rms = np.sqrt((distances @ distances) / (n - 1))
        peak = 0.0
        for j in range(n):
            z[j] = distances[j] / rms
            peak = max(peak, z[j])
        fast = peak < 300 * tau
        if fast:
            for j in range(n):
                odds[j] = np.exp(-z[j] / tau)
            odds[i] = 0.0
        grad.fill(0.0)
        if projected:
            if mrre:
                values[i, 0] = _false(
                    z,
                    odds,
                    i,
                    k,
                    tau,
                    fast,
                    penalty[i],
                    grad,
                    previous,
                    current,
                    scratch,
                    active,
                )
            else:
                if not fast or not _cutoff(odds, k, k / odds.sum(), current):
                    part = np.partition(z, k)
                    shift = (part[k] + part[k + 1 :].min()) / 2.0
                    if fast:
                        _soft_top_k(z, odds, k, i, tau, True, current, shift / tau)
                    else:
                        _soft_top_k(z - shift, odds, k, i, tau, False, current)
                if classes is not None:
                    for j in range(n):
                        scratch[j] = 1.0 if classes[i] != classes[j] else 0.0
                elif lcmc:
                    scratch.fill(1.0)
                    for pos in range(offsets[i], offsets[i + 1]):
                        scratch[ids[pos]] = 0.0
                else:
                    for j in range(n):
                        code = penalty[i, j]
                        scratch[j] = boundary[i] if code == 1 else 0.5 * code
                    if ca_classes is not None:
                        # Only cross-class gains incur the original rank excess.
                        for j in range(n):
                            if ca_classes[j] == ca_classes[i]:
                                scratch[j] = 0.0
                values[i, 0] = _weighted_gradient(current, scratch, tau, grad)
        if original:
            a, b = offsets[i], offsets[i + 1]
            values[i, 1] = _original_neighbors(
                z,
                odds,
                i,
                k,
                tau,
                fast,
                ids[a:b],
                weights[a:b],
                grad,
                mrre,
                scratch,
                ca_classes,
            )
        if d == 2:
            _backprop_2d(y, i, distances, rms, z, grad, gradient)
        else:
            _accumulate_distances(y, i, distances, rms, z, grad, gradient)
    return gradient


def _settings(metric, name, objective, temperature):
    if metric in {"lcmc", "nh", "nd"}:
        projected, original = True, False
    else:
        directions = MRRE_DIRECTIONS if metric == "mrre" else TNC_DIRECTIONS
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
    return projected, original, tau


def rank_loss(
    runner,
    emb,
    objective,
    temperature,
    history=None,
    *,
    nh_target=None,
    ca_classes=None,
    inspection=None,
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
    projected, original, tau = _settings(metric, name, objective, temperature)
    directions = MRRE_DIRECTIONS if mrre else TNC_DIRECTIONS
    k = runner._metrics[0].params["k"]
    n = len(emb)
    if inspection is not None and (
        (nh and nh_target.constant_hit is not None) or ((lcmc or nd) and k == n - 1)
    ):
        inspection.peak()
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
                if objective in (None, key, "mean"):
                    history.setdefault("soft_mrre_" + key, []).append(1.0)
        return emb[0, 0] * 0.0
    if history is None and inspection is not None:
        from ._rank_mps import supported, try_nd, try_rank

        if not supported(n, k, tau):
            result = None
        elif nd:
            result = try_nd(runner, emb, k, tau, inspection)
        else:
            target = (
                nh_target if nh else _target(runner, k, projected and not lcmc, metric)
            )
            result = try_rank(
                runner,
                emb,
                target,
                metric,
                ca_classes,
                k,
                tau,
                projected,
                original,
                inspection,
            )
        if result is not None:
            return result
    if inspection is not None:
        inspection.peak()
    unit = _projection_unit(emb, name)
    # Separate the device transfer from the cast. MPS does not support
    # a direct float64 conversion during the copy on some PyTorch builds.
    y = emb.detach().cpu().double().numpy()
    if unit < 1:
        y = np.where(y.max(axis=0) == y.min(axis=0), 0.0, y)
    y = np.ascontiguousarray(y / unit)
    # MRRE solves k cutoffs per row, so parallelism pays off earlier.
    rows_per_worker = 128 if nd else (48 if mrre else 72)
    workers = min(4, torch.get_num_threads(), max(1, n // rows_per_worker))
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

    parts = row_blocks(
        cpu_pool(workers),
        workers,
        n,
        _rows,
        y,
        k,
        tau,
        projected,
        original,
        mrre,
        lcmc,
        target.penalty,
        target.boundary,
        target.neighbors,
        target.offsets,
        target.weights,
        target.classes,
        ca_classes,
        values,
    )
    gradient = parts[0]
    for part in parts[1:]:
        gradient += part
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
            if objective in (None, key, "mean"):
                history.setdefault(prefix + key, []).append(float(1.0 - losses[i]))
    count = int(projected) + int(original)
    return _first_order(
        emb, name, losses.sum() / count, gradient / (denom * count) / unit
    )


def _first_order(emb, name, loss, gradient):
    import torch

    value = emb.new_tensor(loss)
    cpu_double = emb.device.type == "cpu" and emb.dtype == torch.float64
    if not (np.isfinite(loss) if cpu_double else torch.isfinite(value)):
        raise FloatingPointError(f"Nonfinite {name} loss")
    if not (torch.is_grad_enabled() and emb.requires_grad):
        return value
    grad = torch.from_numpy(gradient).to(dtype=emb.dtype).to(emb.device)
    if not (np.isfinite(gradient).all() if cpu_double else torch.isfinite(grad).all()):
        raise FloatingPointError(f"Nonfinite {name} gradient")

    return _attach_first_order(emb, value, grad)


def _attach_first_order(emb, value, grad):
    import torch

    if not (torch.is_grad_enabled() and emb.requires_grad):
        return value

    return _first_order_op().apply(emb, value, grad)


@lru_cache(maxsize=1)
def _first_order_op():
    import torch

    class FirstOrder(torch.autograd.Function):
        @staticmethod
        def forward(ctx, points, value, grad):
            ctx.save_for_backward(grad)
            return value

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, upstream):
            return upstream * ctx.saved_tensors[0], None, None

    return FirstOrder
