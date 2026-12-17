"""Fixed-label Silhouette, Caliński-Harabasz and Davies-Bouldin scores."""

from decimal import Context, Decimal, localcontext
from enum import Enum
from fractions import Fraction
from math import fsum, isfinite
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist

from .utils.validation import as_finite_2d, validate_labels, validate_positive_real
from .utils.vectorized import iter_row_blocks

IVMMeasure = Literal["silhouette", "calinski_harabasz", "davies_bouldin"]


class _Default(Enum):
    OMITTED = "omitted"


_DEFAULT = _Default.OMITTED


def resolve_options(measure, p=_DEFAULT, q=_DEFAULT):
    """Retain the two exponents only for Davies-Bouldin."""
    if not isinstance(measure, str):
        raise TypeError("measure must be a string")
    name = measure.lower()
    if name not in get_args(IVMMeasure):
        raise ValueError(
            f"Invalid internal validation measure '{measure}'. Choose from {get_args(IVMMeasure)}"
        )
    if name != "davies_bouldin":
        if p is not _DEFAULT or q is not _DEFAULT:
            raise ValueError("p and q apply only to davies_bouldin")
        return {"measure": name}
    p = 2.0 if p is _DEFAULT else validate_positive_real(p, "p")
    q = 1.0 if q is _DEFAULT else validate_positive_real(q, "q")
    if p < 1:
        raise ValueError("p must be at least one")
    return {"measure": name, "p": p, "q": q}


def _integer_rows(y):
    """Use one dyadic unit. It cancels in each of the three ratios."""
    if y.dtype.kind in "iu":
        return y.tolist()
    ratios = [[v.as_integer_ratio() for v in row] for row in y.tolist()]
    unit = max(d for row in ratios for _, d in row)
    return [[a * (unit // d) for a, d in row] for row in ratios]


def _squared(v):
    return sum(x * x for x in v)


def _wide_rows(y, labels, sizes):
    """Handle scales too far apart to safely square in one float64 unit."""
    rows = _integer_rows(y)
    scores = np.zeros(len(rows))
    with localcontext(Context(prec=50)):
        for i, (row, group) in enumerate(zip(rows, labels, strict=True)):
            if sizes[group] == 1:
                continue
            sums = [Decimal(0)] * len(sizes)
            for other, rival in zip(rows, labels, strict=True):
                sums[rival] += Decimal(
                    _squared(a - b for a, b in zip(row, other, strict=True))
                ).sqrt()
            a = sums[group] / int(sizes[group] - 1)
            b = min(s / int(sizes[j]) for j, s in enumerate(sums) if j != group)
            if a != b:
                scores[i] = float((b - a) / max(a, b))
    return scores


def _silhouette_rows(y, labels, sizes):
    # Direct differences avoid cancellation in ||x||² + ||y||² - 2<x,y>.
    # Keep headroom for squaring the smallest nonzero coordinate difference.
    if y.dtype.kind in "iu" and (int(y.max()) > 2**53 or int(y.min()) < -(2**53)):
        return _wide_rows(y, labels, sizes)
    y = y.astype(float, copy=False)
    exponents = np.frexp(y[y != 0])[1]
    if exponents.size:
        low, high = int(exponents.min()), int(exponents.max())
        if high - low > 880:
            return _wide_rows(y, labels, sizes)
        if low < -440 or high > 440:
            y = np.ldexp(y, -(low + high) // 2)

    n = len(y)
    scores = np.zeros(n)
    order = np.argsort(labels, kind="stable")
    grouped = y[order]
    starts = np.cumsum(sizes) - sizes
    for block in iter_row_blocks(n, 8 * (n + len(sizes))):
        distances = cdist(y[block], grouped)
        sums = np.add.reduceat(distances, starts, axis=1)
        del distances
        groups = labels[block]
        idx = np.arange(len(groups)), groups
        own = sums[idx] / np.maximum(sizes[groups] - 1, 1)
        sums[idx] = np.inf
        sums /= sizes
        other = sums.min(axis=1)
        valid = (sizes[groups] > 1) & (own != other)
        np.divide(other - own, np.maximum(own, other), out=scores[block], where=valid)
        del sums
    return scores


def _calinski_harabasz(groups, sums):
    # Exact sums of squares avoid both rounded centroids and cancellation.
    n = sum(map(len, groups))
    k = len(groups)
    total = sum(_squared(row) for g in groups for row in g)
    within = total - sum(
        Fraction(_squared(s), len(g)) for s, g in zip(sums, groups, strict=True)
    )
    if not within:
        if all(g[0] == groups[0][0] for g in groups):
            raise ValueError("CH is undefined when all observations coincide")
        raise ValueError("CH requires positive within-class scatter")
    grand = map(sum, zip(*sums, strict=True))
    between = total - Fraction(_squared(grand), n) - within
    return float(between * (n - k) / (within * (k - 1)))


def _power(values, exponent, *, average):
    """Scaled power sum root, optionally dividing by count before the root."""
    largest = max(values)
    if not largest:
        return largest
    count = len(values) if average else 1
    power = Decimal.from_float(exponent)
    # As q approaches zero the scaled mean can be extremely close to one.
    # Preserve the small difference before taking the reciprocal power.
    with localcontext() as ctx:
        ctx.prec += max(0, -power.adjusted())
        scaled = sum((v / largest) ** power for v in values) / count
        return largest * scaled ** (1 / power)


def _scatter(group, center_sum, q):
    size = len(group)
    squares = [
        _squared(size * x - s for x, s in zip(row, center_sum, strict=True))
        for row in group
    ]
    if q == 2:
        return (Decimal(sum(squares)) / size).sqrt() / size
    radii = [Decimal(v).sqrt() for v in squares]
    if q == 1:
        return sum(radii) / (size * size)
    if q == 0.5:
        return (sum(v.sqrt() for v in radii) / size) ** 2 / size
    return _power(radii, q, average=True) / size


def _davies_bouldin(groups, sums, p, q):
    sizes = list(map(len, groups))
    k = len(groups)
    centers = {
        tuple(Fraction(v, size) for v in s) for size, s in zip(sizes, sums, strict=True)
    }
    if len(centers) != k:
        raise ValueError("DB is undefined for coincident class centroids")
    with localcontext(Context(prec=50)):
        scatter = [_scatter(g, s, q) for g, s in zip(groups, sums, strict=True)]
        worst = [Decimal(0)] * k
        # Pairs of zero-radius classes contribute zero. Check collisions
        # above even when only one class has more than one observation.
        order = sorted(range(k), key=lambda i: not scatter[i])
        for pos, i in enumerate(order):
            if not scatter[i]:
                break
            for j in order[pos + 1 :]:
                # Compare unrounded centers by cross multiplication.
                gap = [
                    abs(a * sizes[j] - b * sizes[i])
                    for a, b in zip(sums[i], sums[j], strict=True)
                ]
                if p == 2:
                    distance = Decimal(_squared(gap)).sqrt()
                elif p == 1:
                    distance = Decimal(sum(gap))
                else:
                    distance = _power(list(map(Decimal, gap)), p, average=False)
                distance /= sizes[i] * sizes[j]
                ratio = (scatter[i] + scatter[j]) / distance
                worst[i] = max(worst[i], ratio)
                worst[j] = max(worst[j], ratio)
        result = float(sum(worst) / k)
    if not isfinite(result):
        raise OverflowError("DB score exceeds float64 range")
    return result


def measure(
    emb: npt.NDArray,
    label: npt.NDArray,
    measure: IVMMeasure | str = "silhouette",
    *,
    p=_DEFAULT,
    q=_DEFAULT,
) -> dict:
    """Evaluate one fixed-label score. DB uses center norm p=2 and radius mean q=1 by default."""
    options = resolve_options(measure, p, q)
    name = options["measure"]
    y = as_finite_2d(emb, "emb")
    if y.dtype.kind not in "iuf":
        raise TypeError("emb must contain real coordinates")
    if y.dtype.kind == "f":
        y = as_finite_2d(y.astype(float, copy=False), "emb")
    label = validate_labels(label, len(y), min_classes=2)
    _, labels, sizes = np.unique(label, return_inverse=True, return_counts=True)
    if len(sizes) == len(y):
        raise ValueError("IVM requires fewer classes than observations")
    if name == "silhouette":
        score = fsum(_silhouette_rows(y, labels, sizes)) / len(y)
    else:
        groups = [[] for _ in sizes]
        for group, row in zip(labels, _integer_rows(y), strict=True):
            groups[group].append(row)
        sums = [tuple(map(sum, zip(*group, strict=True))) for group in groups]
        if name == "calinski_harabasz":
            score = _calinski_harabasz(groups, sums)
        else:
            score = _davies_bouldin(groups, sums, options["p"], options["q"])
    return {name: score}
