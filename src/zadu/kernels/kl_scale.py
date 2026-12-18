"""One-dimensional global search for the scale-normalized Student loss.

Work in log squared scale. Bounds control search error in real arithmetic
for fixed input probabilities. They exclude fitting and float rounding.
"""

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, xlogy

SEARCH_TOLERANCE = 1e-8
MAX_SPLITS = 100000


def _objective(u, mass, zeros, constant):
    """Accelerate repeated evaluations with second-order Taylor sums.

    At log-distance offsets |d| <= .0005, the absolute softplus remainder
    and relative logistic remainder are each <= exp(.0005)*.0005**3/6.
    Including log normalization, total loss error is below 5e-11 nats.
    The returned score always uses all pairs.
    """
    if len(u) <= 5000:

        def exact(t):
            h = np.logaddexp(0.0, t + u)
            shift = 0.0 if zeros else h.min()
            h -= shift
            return constant + float(mass @ h) + math.log(zeros + np.exp(-h).sum())

        return exact

    step = 0.001
    index = np.rint((u - u.min()) / step).astype(np.int64)
    # Bound histogram storage on widely separated clusters.
    if index.max() > 4 * len(u):
        bins, index = np.unique(index, return_inverse=True)
        index = index.ravel()
    else:
        bins = np.arange(index.max() + 1)
    centers = u.min() + step * bins
    offset = u - centers[index]
    counts = np.bincount(index)
    keep = counts > 0
    centers = centers[keep]
    counts = counts[keep]

    def sums(v):
        return np.bincount(index, weights=v)[keep]

    m = sums(mass)
    c1, c2 = sums(offset), sums(0.5 * offset**2)
    m1, m2 = sums(mass * offset), sums(0.5 * mass * offset**2)

    def approximate(t):
        h = np.logaddexp(0.0, centers + t)
        f = expit(-centers - t)
        g = 1 - f
        if not zeros:
            h -= h.min()
        normal = zeros + np.exp(-h) @ (counts - g * c1 + g * (g - f) * c2)
        return constant + float(m @ h + g @ m1 + (g * f) @ m2) + math.log(normal)

    return approximate


def _curvature(left, right, smallest, count, zeros):
    # F'' = Var_Q(h) + (E_P - E_Q)[h(1-h)], h = sigmoid(t+u).
    # In the tails the 1/2 bound can be much larger than both terms.
    high = expit(right)
    positive_low = expit(left + smallest)
    low = 0.0 if zeros else positive_low
    span = high - low
    variance = span**2 / 4
    if zeros:
        variance = min(variance, count * expit(-left - smallest) / zeros)
    return variance + min(0.25, span, high, expit(-left - smallest))


def infinity_delta(p, negative_logs):
    """F(alpha) - F(infinity) without subtracting nearly equal losses.

    negative_logs = -log(alpha**2 * distance**2) in the right tail.
    Q(infinity) is proportional to the inverse squared distances.
    """
    inverse = np.exp(negative_logs)
    weights = np.exp(negative_logs - negative_logs.max())
    change = float(weights @ (inverse / (1 + inverse))) / weights.sum()
    return float(p @ np.log1p(inverse)) + math.log1p(-change)


def optimize(p, logs, raw, loss):
    """Compare the two limits and all intervals that could improve the best."""
    mask = np.isfinite(logs)
    zeros = len(p) - int(mask.sum())
    info = dict(
        unscaled=raw, search_tolerance=SEARCH_TOLERANCE, subdivisions=0, alpha=None
    )
    if logs.min() == logs.max():
        return raw, dict(info, location="constant")
    if p.min() == p.max():
        # A uniform input matches the zero-scale limit exactly. Even a
        # tiny nonconstant output can round to uniform at the raw scale.
        return 0.0, dict(info, location="zero")

    maximum = float(logs.max())
    u = logs[mask] - maximum
    smallest = float(u.min())
    mass = p[mask]
    uniform = loss(p, np.zeros_like(logs))
    if zeros:
        # Positive distances lose all limiting mass when duplicates exist.
        limit = math.inf if mass.any() else loss(p[~mask], np.zeros(zeros))
    else:
        limit = loss(p, -u)
    best, where, t = min(
        (uniform, "zero", -math.inf),
        (limit, "infinity", math.inf),
        (raw, "finite", maximum),
    )
    if best > 0 and mass.any():
        fn = _objective(u, mass, zeros, float(xlogy(p, p).sum()))
        # Left perturbation <= exp(left). On the right without zeros use
        # exp(-right-min(u)). With zeros the positive-distance contribution
        # increases, and log normalizer can fall by at most count*w_max/zeros.
        left = math.log(SEARCH_TOLERANCE / 4)
        right = -left - smallest + math.log(max(1, len(u) / max(1, zeros)))
        a, b = fn(left), fn(right)
        for value, s in ((a, left), (b, right)):
            if value < best:
                best, where, t = value, "finite", s
        stack = [(left, right, a, b)]
        while stack:
            lo, hi, a, b = stack.pop()
            curvature = _curvature(lo, hi, smallest, len(u), zeros)
            lower = min(a, b) - curvature * (hi - lo) ** 2 / 8
            if max(0.0, lower) >= best - SEARCH_TOLERANCE / 2:
                continue
            if info["subdivisions"] >= MAX_SPLITS:
                raise ArithmeticError(
                    "t-SNE scale search exhausted its subdivision budget"
                )
            mid = (lo + hi) / 2
            value = fn(mid)
            info["subdivisions"] += 1
            if value < best:
                best, where, t = value, "finite", mid
            stack.extend(((lo, mid, a, value), (mid, hi, value, b)))

        # Polish only after global exploration. Retain the previous candidate
        # if the bounded local minimizer misses it.
        if where == "finite":
            fit = minimize_scalar(
                lambda shift: fn(t + shift),
                bounds=(-0.05, 0.05),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if fit.fun < best:
                t += fit.x
            log_weights = np.zeros_like(logs)
            log_weights[mask] = -np.logaddexp(0.0, t + u)
            best, where, t = min(
                (loss(p, log_weights), "finite", t),
                (uniform, "zero", -math.inf),
                (limit, "infinity", math.inf),
                (raw, "finite", maximum),
            )
    # Resolve sub-ulp differences in inverse squared scale.
    if (
        where == "finite"
        and not zeros
        and t + smallest > 10
        and limit <= raw
        and infinity_delta(p, -t - u) >= 0
    ):
        best, where = limit, "infinity"
    info["location"] = where
    if where == "finite":
        log_alpha = (t - maximum) / 2
        info["log_alpha"] = log_alpha
        if -745 < log_alpha < math.log(np.finfo(float).max):
            info["alpha"] = math.exp(log_alpha)
    return best, info
