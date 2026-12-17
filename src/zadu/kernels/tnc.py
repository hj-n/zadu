"""T&C penalties with a single uniform priority order shared by both spaces."""

from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

from .ranking import DEFAULT_WORK_BYTES, RANK_CELL_BYTES, RankRow, rank_rows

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


def _bounds(row, n):
    lo = np.empty(n, dtype=np.int64)
    hi = np.empty_like(lo)
    lo[row.indices], hi[row.indices] = row.intervals()
    return lo, hi


def _direction(base, target, ids, k, joint):
    lo, hi = base
    left, right = target
    end = int(right[ids[k - 1]])
    sure = k if end == k else int(left[ids[k - 1]]) - 1
    # Always selected in the target. For a uniform base rank in [L,H],
    # sum the positive excesses, including ties wholly beyond k.
    low = lo[ids[:sure]]
    high = hi[ids[:sure]]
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
    if end > k:
        # Candidates in the target boundary group with the same base
        # interval have the same peers by count, hence equal expectation.
        group = ids[sure:end]
        w, h = len(group), k - sure - 1
        starts, reps, counts = np.unique(
            lo[group], return_index=True, return_counts=True
        )
        ends = hi[group[reps]]
        # Sum the three coefficients before doing rational arithmetic.
        # A collapsed projection can have thousands of distinct base ranks.
        beyond = starts >= k
        if beyond.any():
            sizes = counts[beyond]
            e = int(sizes @ (starts[beyond] - k))
            c = int(sizes @ (sizes - 1))
            a = int(sizes @ (ends[beyond] - starts[beyond])) - c
            total += _linear(a, c, e, w, h)
        # At most one overlapping base interval needs the full joint law.
        for p in np.flatnonzero((~beyond) & (ends > k)):
            c = int(counts[p]) - 1
            a = int(ends[p] - starts[p]) - c
            total += int(counts[p]) * joint(a, w - 1 - c, c, int(starts[p]) - k, h)
    return float(total)


def _distance_rows(points, distance_block, rows):
    for start in range(0, len(points), rows):
        block = distance_block(points[start : start + rows], points)
        for i, distances in enumerate(block, start):
            ids = np.argsort(distances, kind="stable")
            ids = ids[ids != i]
            ordered = distances[ids]
            yield RankRow(ids, ordered[:-1] == ordered[1:])


def expected_penalties(
    orig, emb, ks, *, work_bytes=DEFAULT_WORK_BYTES, distance_block=None
):
    """Return (k, direction, anchor) penalties without retaining all ranks."""
    n = len(orig)
    rows = min(n, max(1, work_bytes // (EXPECTED_CELL_BYTES * n)))
    xs = (
        rank_rows(orig, n - 1, rows)
        if distance_block is None
        else _distance_rows(orig, distance_block, rows)
    )
    ys = rank_rows(emb, n - 1, rows)
    result = np.zeros((len(ks), 2, n))
    joint = lru_cache(maxsize=512)(_joint)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if not (x.tied.any() or y.tied.any()):
            rx, ry = x.inverse(n), y.inverse(n)
            for j, k in enumerate(ks):
                result[j, 0, i] = np.maximum(rx[y.indices[:k]] - k, 0).sum()
                result[j, 1, i] = np.maximum(ry[x.indices[:k]] - k, 0).sum()
        elif not (
            np.array_equal(x.indices, y.indices) and np.array_equal(x.tied, y.tied)
        ):
            bx, by = _bounds(x, n), _bounds(y, n)
            for j, k in enumerate(ks):
                result[j, 0, i] = _direction(bx, by, y.indices, k, joint)
                result[j, 1, i] = _direction(by, bx, x.indices, k, joint)
    return result
