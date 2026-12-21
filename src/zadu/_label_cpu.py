"""Planar Label T&C with pair-specific soft DSC margins."""

import math

import numpy as np
from numba import njit

from ._pair_cpu import attach, scaled
from ._pair_loss import _projection_unit

_LOG_MAX = math.log(np.finfo(np.float64).max)


@njit(cache=True, nogil=True)
def _planar(y, ids, counts, first, order, offsets, target, tau, trust, continuity):
    # Keep one residual per point and one derivative per moving centroid.
    centers = np.zeros((len(counts), 2))
    changes = np.zeros_like(centers)
    within = np.zeros(len(counts))
    residual = np.empty_like(y)
    grad = np.zeros_like(y)
    for i, c in enumerate(ids):
        for t in range(2):
            residual[i, t] = y[i, t] - y[first[c], t]
            centers[c, t] += residual[i, t]
    for c in range(len(counts)):
        centers[c] /= counts[c]
    for i, c in enumerate(ids):
        for t in range(2):
            residual[i, t] -= centers[c, t]
            within[c] += residual[i, t] ** 2
    for c in range(len(counts)):
        for t in range(2):
            centers[c, t] += y[first[c], t] - y[first[0], t]
    pair = 0
    lt = lc = 0.0
    slopes = np.empty(len(y))
    for a in range(len(counts)):
        for b in range(a + 1, len(counts)):
            size = counts[a] + counts[b]
            dx = centers[a, 0] - centers[b, 0]
            dy = centers[a, 1] - centers[b, 1]
            gap = dx * dx + dy * dy
            radius = (counts[a] / size) * (counts[b] / size) * gap + (
                within[a] + within[b]
            ) / size
            if not radius > 1e-12:
                return np.nan, np.nan, grad
            score = radial = 0.0
            minimum = np.inf
            for c, sign in ((a, 1.0), (b, -1.0)):
                for j in range(offsets[c], offsets[c + 1]):
                    i = order[j]
                    margin = (
                        gap + 2 * sign * (dx * residual[i, 0] + dy * residual[i, 1])
                    ) / radius
                    minimum = min(minimum, margin)
                    exponent = -margin / tau
                    p = 0.0 if exponent > _LOG_MAX else 1.0 / (1.0 + math.exp(exponent))
                    score += p
                    slopes[i] = p * (1.0 - p)
                    radial += slopes[i] * margin
            delta = target[pair] - score / size
            pair += 1
            # A change in sign selects a different ReLU derivative.
            # Resolve close pairs on the original torch graph.
            if delta == 0.0 and minimum > 40 * tau:
                # The entire pair is saturated at one in float64.
                continue
            if abs(delta) <= 1e-11:
                return np.nan, np.nan, grad
            lt += max(delta, 0.0)
            lc += max(-delta, 0.0)
            coeff = (-trust if delta > 0 else continuity) * 2.0 / (size * radius * tau)
            if coeff == 0.0:
                continue
            # The margin numerator is ||y-center_other||² - ||y-center_own||².
            # The radius derivative is 2*(y - pair_mean)/size.
            for c, other, sign in ((a, b, 1.0), (b, a, -1.0)):
                fraction = counts[other] / size
                for j in range(offsets[c], offsets[c + 1]):
                    i = order[j]
                    for t in range(2):
                        diff = sign * (dx if t == 0 else dy)
                        r = residual[i, t]
                        grad[i, t] += coeff * (
                            slopes[i] * diff - radial * (r + fraction * diff) / size
                        )
                        changes[c, t] += coeff * slopes[i] * r
                        changes[other, t] -= coeff * slopes[i] * (r + diff)
    for i, c in enumerate(ids):
        for t in range(2):
            grad[i, t] += changes[c, t] / counts[c]
    return lt, lc, grad


def planar_loss(emb, partition, tau, target, direction, author, history, reference):
    import torch

    if emb.dtype != torch.float64 or emb.device.type != "cpu" or not 1e-3 <= tau <= 1e3:
        return None
    unit = _projection_unit(emb, "Label T&C", allow_collapsed=True)
    y = scaled(emb, unit)
    if y is None or np.max(np.abs(y)) > 4.0:
        return None
    ids, counts, first = (t.numpy() for t in partition)
    order = np.argsort(ids, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.intp)))
    trust = float(direction != "continuity")
    continuity = float(direction != "trustworthiness")
    lt, lc, grad = _planar(
        y, ids, counts, first, order, offsets, target.numpy(), tau, trust, continuity
    )
    if not math.isfinite(lt + lc):
        return None
    scale = (2.0 if author else 1.0) / len(target)
    if history is not None:
        history.setdefault("soft_label_trustworthiness", []).append(1.0 - scale * lt)
        history.setdefault("soft_label_continuity", []).append(1.0 - scale * lc)
    factor = scale / (trust + continuity)
    value = emb.new_tensor((lt * trust + lc * continuity) * factor)
    grad *= factor / unit
    return attach(emb, value, torch.from_numpy(grad), reference)
