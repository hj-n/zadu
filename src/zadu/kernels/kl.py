"""Forward density, conditional Gaussian and joint Student KL in nats."""

import math

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from zadu.engine.resources import KLGeometry

from . import dtm
from .kl_scale import infinity_delta, optimize


def density(p, q):
    """Sum p log(p/q) - p + q, avoiding cancellation within each term."""
    close = np.abs(p - q) < 0.5 * q
    terms = np.empty_like(p)
    # Subtract logs directly for extreme ratios, including subnormal caches.
    a, b = p[~close], q[~close]
    terms[~close] = a * (np.log(a) - np.log(b)) + (b - a)
    t = (p[close] - q[close]) / q[close]
    values = (1 + t) * np.log1p(t) - t
    tiny = np.abs(t) < 1e-3
    x = t[tiny]
    values[tiny] = sum((-1) ** k * x**k / (k * (k - 1)) for k in range(2, 9))
    terms[close] = q[close] * values
    return math.fsum(terms)


def geometry(points, matrix=None):
    if matrix is not None:
        return KLGeometry(matrix, 0)
    scaled, exponent, distance = dtm.euclidean(points)
    if distance is cdist:
        return KLGeometry(cdist(scaled, scaled, "sqeuclidean"), exponent, True)
    return KLGeometry(distance(scaled, scaled), exponent)


def _dyadic_points(points):
    """Resolve ambiguous nearest ties using the input floats as dyadics."""
    ratios = [[float(v).as_integer_ratio() for v in row] for row in points]
    denominator = max(b for row in ratios for _, b in row)
    return [[a * (denominator // b) for a, b in row] for row in ratios]


def _exact_gaps(data, i):
    row = [sum((x - y) ** 2 for x, y in zip(data[i], r, strict=True)) for r in data]
    low = min(row[:i] + row[i + 1 :])
    gaps = [v - low if j != i else 0 for j, v in enumerate(row)]
    return np.array([math.log(v) if v else -math.inf for v in gaps])


def _fit(gaps, perplexity, *, logarithmic=False):
    """Solve entropy in log precision with a bracket spanning all gaps."""
    target = math.log(perplexity)
    if logarithmic:
        upper = 6 - float(np.min(gaps[np.isfinite(gaps)]))
        lower = -25 - float(gaps.max())
    else:
        upper = 6 - math.log(float(gaps[gaps > 0].min()))
        lower = -25 - math.log(float(gaps.max()))
        if upper > 700 or upper - lower > 700:
            with np.errstate(divide="ignore"):
                return _fit(np.log(gaps), perplexity, logarithmic=True)

    # Near an integer entropy plateau, subtracting log(k) can erase the
    # entire residual. Split off the top k neighbors. Their entropy deficit
    # is KL to uniform, which has a cancellation-safe evaluation above.
    split = None
    k = int(perplexity)
    if k == perplexity and 1 < k < len(gaps):
        ordered = np.partition(gaps, (k - 1, k))
        if (
            ordered[k] - ordered[k - 1] > 14
            if logarithmic
            else ordered[k - 1] < 1e-6 * ordered[k]
        ):
            split = gaps < ordered[k]

    def energy(b):
        if logarithmic:
            return np.exp(np.minimum(gaps + b, 7.0))
        return gaps * math.exp(b)

    def residual(b):
        z = energy(b)
        w = np.exp(-z)
        total = w.sum()
        if split is not None:
            head = w[split].sum()
            a = w[split] / head
            if np.min(a) > 0.5 / k:
                tail = w[~split]
                change = tail @ (z[~split] - a @ z[split]) / total
                return (
                    math.log1p(tail.sum() / head)
                    + change
                    - density(a, np.full(k, 1 / k))
                )
        return math.log(total) + float(np.dot(w, z)) / total - target

    lo, hi = residual(lower), residual(upper)
    if lo <= 0:
        root = lower
    elif hi >= 0:
        root = upper
    else:
        root = brentq(residual, lower, upper, xtol=1e-14)
    w = np.exp(-energy(root))
    return w / w.sum()


def conditional(points, perplexity, matrix=None):
    """Match input row entropy, including both limiting distributions."""
    n = len(points)
    if perplexity == n - 1:
        result = np.full((n, n), 1 / (n - 1))
        np.fill_diagonal(result, 0)
        return result
    if matrix is None:
        scaled, _, distance = dtm.euclidean(points)
        mixed = distance is not cdist
        # Small integer coordinates have exactly representable sums of
        # squares, including ties. Avoid arbitrary precision in this case.
        integer_grid = np.max(np.abs(scaled)) <= math.sqrt(
            2**51 / scaled.shape[1]
        ) and np.array_equal(scaled, np.trunc(scaled))
        squared = cdist(scaled, scaled, "sqeuclidean") if not mixed else None
    else:
        mixed = False
        maximum = matrix.max()
        squared = np.array(matrix, dtype=np.float64, copy=True)
        if maximum:
            squared /= maximum
        np.square(squared, out=squared)
    result = np.zeros((n, n))
    dyadics = None
    for i in range(n):
        exact = mixed
        if not mixed:
            row = squared[i]
            row[i] = np.inf
            minimum = row.min()
            # A rounded equality of sums of squares need not be a true tie.
            if matrix is None and minimum and not integer_grid:
                threshold = minimum * (1 + 8 * points.shape[1] * np.finfo(float).eps)
                exact = np.count_nonzero(row <= threshold) > 1
            row -= minimum
            row[i] = 0
        if exact:
            if dyadics is None:
                dyadics = _dyadic_points(points)
            row = _exact_gaps(dyadics, i)
        off = np.delete(row, i)
        nearest = off == (-math.inf if exact else 0.0)
        count = int(nearest.sum())
        if perplexity < count:
            raise ValueError(f"Row {i} requires perplexity in [{count}, {n-1}]")
        if perplexity == count:
            weights = nearest / count
        else:
            weights = _fit(off, perplexity, logarithmic=exact)
        result[i, :i], result[i, i + 1 :] = weights[:i], weights[i:]
    return result


def _loss(p, logq):
    """Include zero-p cells through the linear term in generalized KL."""
    positive = p > 0
    a = p[positive]
    b = logq[positive]
    delta = b - np.log(a)
    near = np.abs(delta) < 0.5
    # q-p-p*log(q/p) is stable near equality, even for small probabilities.
    t = delta[near]
    close = a[near] * (np.expm1(t) - t)
    far = np.exp(b[~near]) - a[~near] * (1 + delta[~near])
    return float(close.sum() + far.sum() + np.exp(logq[~positive]).sum())


def sne(p, output):
    """Output variance is fixed at 1/2. Never fit a second perplexity."""
    losses = []
    for i, row in enumerate(output.distances):
        off = np.delete(row, i)
        nearest = off.min()
        with np.errstate(over="ignore", under="ignore"):
            gaps = off - nearest
            if not output.squared:
                gaps *= off + nearest
            gaps = np.ldexp(gaps, 2 * output.exponent)
        normal = math.log(np.exp(-gaps).sum())
        losses.append(_loss(np.delete(p[i], i), -gaps - normal))
    return math.fsum(losses)


def student_loss(p, log_weights):
    return _loss(p, log_weights - logsumexp(log_weights))


def tsne(conditional, output, scale):
    # Pool both directions of each pair. The two identical factors of two
    # cancel in log(P/Q), even if an ordered mass would round down to zero.
    n = len(conditional)
    i, j = np.triu_indices(n, 1)
    p = (conditional[i, j] + conditional[j, i]) / n
    d = output.distances[i, j]
    del i, j
    with np.errstate(divide="ignore"):
        power = 1 if output.squared else 2
        logs = power * np.log(d) + 2 * output.exponent * math.log(2)
    if p.min() == p.max() and logs.min() == logs.max():
        raw = 0.0
    elif logs.min() > 10:
        # Keep the raw comparison accurate even when all distances are huge.
        limit = student_loss(p, logs.min() - logs)
        delta = infinity_delta(p, -logs)
        raw = limit + delta if delta >= 0 else student_loss(p, -np.logaddexp(0.0, logs))
    else:
        raw = student_loss(p, -np.logaddexp(0.0, logs))
    if scale == "none":
        return raw, {}
    return optimize(p, logs, raw, student_loss)
