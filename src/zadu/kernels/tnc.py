"""T&C penalties with a single uniform priority order shared by both spaces."""

from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np
from numba import config, njit

from .ranking import (
    DEFAULT_WORK_BYTES,
    RANK_CELL_BYTES,
    RankQuery,
    RankRow,
    RankStats,
    rank_queries,
)

# Two live ranking iterators, plus interval arrays and grouping scratch.
EXPECTED_CELL_BYTES = 2 * RANK_CELL_BYTES + 128


def _linear(a, c, e, w, h):
    """Expected signed excess on selection, additive for a fixed target group.

    Given s earlier target peers, the expected numbers of earlier common
    and base-only peers are c*s/(w-1) and a*(s+1)/(w+1). The selected
    positions have s uniform from 0 to h, with total probability (h+1)/w.
    """
    common = Fraction(c * h, 2 * (w - 1)) if c else 0
    return Fraction(h + 1, w) * (e + common + Fraction(a * (h + 2), 2 * (w + 1)))


def _joint(a: int, b: int, c: int, e: int, h: int) -> Fraction:
    """One candidate, with a base-only, b target-only and c common peers.

    e is the first base rank minus k. At most h target peers may precede
    the candidate. All counts exclude the candidate and the anchor.
    """
    if h < 0 or e + a + min(c, h) <= 0:
        return Fraction()
    if a == b == 0:
        # The same s peers precede the candidate in both orders.
        last = max(0, e + h)
        first = max(0, e - 1)
        return Fraction(last * (last + 1) - first * (first + 1), 2 * (c + 1))
    if e >= 0:
        return _linear(a, c, e, b + c + 1, h)

    # Both intervals straddle k. For r earlier target-only peers, count
    # m-subsets of base peers with at most t=h-r common members. Extending
    # each valid subset by one counts each successor m+1 times, after
    # subtracting extensions that cross the common-member limit.
    d = a + b + c
    # For small k, sum just the negative tail and use z+ = z + (-z)+.
    # This avoids scanning a huge base tie when only a few ranks are selected.
    negative_tail = -2 * e <= a + c
    total = _linear(a, c, e, b + c + 1, h) if negative_tail else Fraction()
    stop = -e if negative_tail else a + c + 1
    for r in range(min(b, h) + 1):
        t = h - r
        ways = 1
        target_choices = comb(b, r)
        subsets = comb(d, r)
        loss = 0
        for m in range(stop):
            if negative_tail or m + e > 0:
                total += Fraction(abs(m + e) * target_choices * ways, (d + 1) * subsets)
            if m + 1 == stop or not ways:
                break
            # Loss = (c-t) choose(c,t) choose(a,m-t).
            if m == t and t < c:
                loss = (c - t) * comb(c, t)
            elif m > t:
                loss = loss * (a - m + t + 1) // (m - t)
            ways = ((a + c - m) * ways - loss) // (m + 1)
            subsets = subsets * (d - m - r) // (m + r + 1)
    return total


def _certain(low, high, k):
    """Sum the positive excess averaged over each uniform base rank."""
    beyond = low > k
    total = Fraction(int(np.sum(low[beyond] + high[beyond] - 2 * k)), 2)
    partial = np.flatnonzero((~beyond) & (high > k))
    if partial.size:
        # Only one base tie group can straddle k.
        p = partial[0]
        excess = int(high[p]) - k
        total += Fraction(
            partial.size * excess * (excess + 1), 2 * int(high[p] - low[p] + 1)
        )
    return total


def _boundary(starts, ends, counts, weights, k, w, h, joint):
    """Only weights are label-dependent. All peers affect priority."""
    total = Fraction()
    beyond = starts >= k
    if beyond.any():
        sizes = weights[beyond]
        e = int(sizes @ (starts[beyond] - k))
        c = int(sizes @ (counts[beyond] - 1))
        a = int(sizes @ (ends[beyond] - starts[beyond])) - c
        total += _linear(a, c, e, w, h)
    for p in np.flatnonzero((~beyond) & (ends > k)):
        c = int(counts[p]) - 1
        a = int(ends[p] - starts[p]) - c
        total += int(weights[p]) * joint(a, w - 1 - c, c, int(starts[p]) - k, h)
    return total


def _direction(base, target, k, joint, include, ordinary):
    # Base intervals are in the target prefix's order, including all
    # candidates sharing the last distance.
    lo, hi = base
    ids = target.indices
    sure = end = k
    if len(ids) > k and target.tied[k - 1]:
        gaps = np.flatnonzero(~target.tied) + 1
        p = gaps.searchsorted(k)
        sure = int(gaps[p - 1]) if p else 0
        end = int(gaps[p]) if p < len(gaps) else len(ids)
    selected = ids[:sure]
    low, high = lo[:sure], hi[:sure]
    total = _certain(low, high, k) if ordinary else 0
    filtered = 0
    if include is not None:
        keep = include[selected]
        filtered = _certain(low[keep], high[keep], k)
    if end > k:
        # Group by full base interval before counting eligible candidates.
        group = ids[sure:end]
        w, h = len(group), k - sure - 1
        starts, reps, inverse, counts = np.unique(
            lo[sure:end], return_index=True, return_inverse=True, return_counts=True
        )
        ends = hi[sure:end][reps]
        if ordinary:
            total += _boundary(starts, ends, counts, counts, k, w, h, joint)
        if include is not None:
            weights = np.bincount(inverse[include[group]], minlength=len(counts))
            filtered += _boundary(starts, ends, counts, weights, k, w, h, joint)
    return float(total), float(filtered)


def _distance_rows(points, distance_block, rows):
    for start in range(0, len(points), rows):
        block = distance_block(points[start : start + rows], points)
        for i, distances in enumerate(block, start):
            ids = np.argsort(distances, kind="stable")
            ids = ids[ids != i]
            ordered = distances[ids]
            yield RankQuery(RankRow(ids, ordered[:-1] == ordered[1:]), len(points))


@njit(cache=True, nogil=True)
def _fixed_sums(ids, low, high, k, include):
    """Sum doubled mean excesses when no tie straddles the cutoff."""
    total = filtered = 0
    for pos in range(k):
        excess = max(low[pos] + high[pos] - 2 * k, 0)
        total += excess
        if len(include) and include[ids[pos]]:
            filtered += excess
    return 0.5 * total, 0.5 * filtered


@njit(cache=True, nogil=True)
def _single_boundary(ids, tied, low, high, k, include):
    """One crossing tie. Accumulate twice the excess over one denominator."""
    total = filtered = 0
    if len(ids) > k and tied[k - 1]:
        # Only the target crosses k. Each tied candidate is selected with
        # probability (k - start) / size. A nontrivial base tie can couple
        # its rank to selection, so leave that case to the joint formula.
        start, end = k - 1, k + 1
        while start and tied[start - 1]:
            start -= 1
        while end < len(ids) and tied[end - 1]:
            end += 1
        size = end - start
        for pos in range(start, end):
            if low[pos] != high[pos]:
                return None
            term = 2 * (k - start) * max(low[pos] - k, 0)
            total += term
            if len(include) and include[ids[pos]]:
                filtered += term
    else:
        # Only the base crosses k. Every partial interval is the same
        # tie group, with positive excesses 1 through high - k.
        start, size = k, 1
        for pos in range(k):
            if low[pos] <= k < high[pos]:
                size = high[pos] - low[pos] + 1
                excess = high[pos] - k
                term = excess * (excess + 1)
                total += term
                if len(include) and include[ids[pos]]:
                    filtered += term

    for pos in range(start):
        if low[pos] > k:
            term = size * (low[pos] + high[pos] - 2 * k)
            total += term
            if len(include) and include[ids[pos]]:
                filtered += term
    return total / (2 * size), filtered / (2 * size)


def expected_penalties(
    orig,
    emb,
    ks,
    *,
    ca_ks=(),
    labels=None,
    work_bytes=DEFAULT_WORK_BYTES,
    distance_block=None,
    comparisons=None,
    x_stats=None,
    y_stats=None,
):
    """Return ordinary then class-aware (k, direction, anchor) penalties.

    Compute both requests from one pair of rank streams. A change of
    labels only changes which candidates contribute to the class-aware sum.
    """
    if ca_ks and labels is None:
        raise ValueError("Class-aware penalties require labels")
    n = len(orig)
    rows = min(n, max(1, work_bytes // (EXPECTED_CELL_BYTES * n)))
    width = 0 if comparisons is None else comparisons.emb_indices.shape[1]
    limit = max(width, *ks, *ca_ks)
    xs = (
        rank_queries(orig, limit, rows, x_stats or RankStats())
        if distance_block is None
        else _distance_rows(orig, distance_block, rows)
    )
    ys = rank_queries(emb, limit, rows, y_stats or RankStats())
    result = np.zeros((len(ks) + len(ca_ks), 2, n))
    normal = {k: j for j, k in enumerate(ks)}
    aware = {k: j for j, k in enumerate(ca_ks, len(ks))}
    requests = [
        (k, normal.get(k), aware.get(k)) for k in sorted(normal.keys() | aware.keys())
    ]
    joint = lru_cache(maxsize=512)(_joint)
    no_filter = np.empty(0, dtype=bool)
    compiled_sums = n >= 1024 and not config.DISABLE_JIT
    for i, (qx, qy) in enumerate(zip(xs, ys, strict=True)):
        x, y = qx.row, qy.row
        same_order = np.array_equal(x.indices, y.indices) and np.array_equal(
            x.tied, y.tied
        )
        if same_order and comparisons is None:
            continue
        rx, lx, hx = qx.lookup(y.indices, width)
        ry, ly, hy = qy.lookup(x.indices, width)
        if comparisons is not None:
            comparisons.emb_indices[i] = y.indices[:width]
            comparisons.orig_ranks_of_emb[i] = rx
            comparisons.emb_ranks_of_orig[i] = ry
        if same_order:
            continue
        masks = (None, None)
        if ca_ks:
            same = labels == labels[i]
            masks = (~same, same)
        for k, plain, ca in requests:
            # Priority only changes membership when a tie crosses k.
            # Otherwise every selected candidate contributes its full
            # base interval's mean excess, including class-filtered sums.
            xb = len(x.indices) > k and x.tied[k - 1]
            yb = len(y.indices) > k and y.tied[k - 1]
            # Bound each integer numerator by 2*k*n² <= 2**53 so division
            # rounds just once, as in float(Fraction(...)).
            single = compiled_sums and xb != yb and 2 * k * n * n <= 2**53
            for d, (base, target) in enumerate((((lx, hx), y), ((ly, hy), x))):
                sums = None
                if single:
                    sums = _single_boundary(
                        target.indices,
                        target.tied,
                        base[0],
                        base[1],
                        k,
                        masks[d] if ca is not None else no_filter,
                    )
                if sums is not None:
                    total, filtered = sums
                elif xb or yb:
                    total, filtered = _direction(
                        base,
                        target,
                        k,
                        joint,
                        masks[d] if ca is not None else None,
                        plain is not None,
                    )
                elif compiled_sums:
                    total, filtered = _fixed_sums(
                        target.indices,
                        base[0],
                        base[1],
                        k,
                        masks[d] if ca is not None else no_filter,
                    )
                else:
                    # Twice the excess is integral even for half ranks.
                    low, high = base
                    excess = np.maximum(low[:k] + high[:k] - 2 * k, 0)
                    if plain is not None:
                        total = 0.5 * int(excess.sum())
                    if ca is not None:
                        filtered = 0.5 * int(
                            excess.sum(where=masks[d][target.indices[:k]])
                        )
                if plain is not None:
                    result[plain, d, i] = total
                if ca is not None:
                    result[ca, d, i] = filtered
    return result
