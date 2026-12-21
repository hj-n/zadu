"""Weighted pool-adjacent-violators fit for Kruskal's Stress-1."""

import math

import numpy as np
from numba import njit

# Reuse the same stack for both tie policies, including on disk.
STACK = np.dtype([("weight", np.int64), ("sum", np.float64), ("error", np.float64)])


@njit(cache=True)
def _add(total, value, error):
    """Compensated addition for nonnegative distances or squared lengths."""
    updated = total + value
    if total >= value:
        error += (total - updated) + value
    else:
        error += (value - updated) + total
    return updated, error


@njit(inline="always")
def _scaled(value, factor, shift):
    # Multiplication by a normal binary power is the same scaling as
    # ldexp. Keep ldexp for exponents whose factor could overflow or flush.
    return value * factor if factor else math.ldexp(value, shift)


@njit(cache=True)
def _pool(keys, values, primary, shift, factor, weights, sums, errors):
    """Return stack size and block count. An empty stack means an exact fit."""
    # When v is feasible, it is itself a zero-loss solution. Computing
    # rounded means can otherwise merge adjacent, distinct levels.
    blocks = 1
    for i in range(1, keys.size):
        if not primary and keys[i] == keys[i - 1]:
            if values[i] != values[i - 1]:
                break
        elif values[i] < values[i - 1]:
            break
        else:
            blocks += 1
    else:
        return 0, blocks

    top = start = 0
    while start < keys.size:
        stop = start + 1
        total = _scaled(values[start], factor, shift)
        correction = 0.0
        # Primary starts with individual observations sorted by (u, v).
        # Secondary starts with one weighted block per exact u.
        if not primary:
            while stop < keys.size and keys[stop] == keys[start]:
                total, correction = _add(
                    total, _scaled(values[stop], factor, shift), correction
                )
                stop += 1
        weight = stop - start
        while top:
            left = top - 1
            if (sums[left] + errors[left]) / weights[left] <= (
                total + correction
            ) / weight:
                break
            total, correction = _add(total, sums[left], correction + errors[left])
            weight += weights[left]
            top -= 1
        weights[top], sums[top], errors[top] = weight, total, correction
        top += 1
        start = stop

    return top, top


@njit(inline="always")
def _level(values, start, stop, total, error, factor, shift):
    level = (total + error) / (stop - start)
    # For identical observations the fitted level is that exact value.
    # Rounding the sum and then dividing can move it by one ulp.
    if stop > start + 1 and values[start] == values[stop - 1]:
        for j in range(start + 1, stop):
            if values[j] != values[start]:
                break
        else:
            level = _scaled(values[start], factor, shift)
    return level


@njit(cache=True)
def _fit(keys, values, primary, shift, factor, weights, sums, errors):
    top, blocks = _pool(keys, values, primary, shift, factor, weights, sums, errors)
    if not top:
        return 0.0, blocks
    # Read each observed length again. Subtracting pooled sums of squares
    # can erase a small residual or manufacture one for a perfect fit.
    start = 0
    energy = energy_err = loss = loss_err = peak = 0.0
    for block in range(top):
        stop = start + weights[block]
        level = _level(values, start, stop, sums[block], errors[block], factor, shift)
        for i in range(start, stop):
            v = _scaled(values[i], factor, shift)
            energy, energy_err = _add(energy, v * v, energy_err)
            delta = abs(v - level)
            if delta == 0:
                continue
            if delta > peak:
                ratio = peak / delta
                loss = (loss + loss_err) * ratio * ratio
                loss_err = 0.0
                peak = delta
            loss, loss_err = _add(loss, (delta / peak) ** 2, loss_err)
        start = stop
    return peak * math.sqrt((loss + loss_err) / (energy + energy_err)), top


def scores(keys, values, modes, stack=None):
    """Fit requested policies on ordered pairs, optionally backed by a memmap.

    An in-memory caller owns a writable copy of the ordered v vector.
    External runs already use v as the secondary sort key, even across runs.
    """
    maximum = float(values.max())
    if not math.isfinite(maximum) or not np.isfinite(keys[-1]):
        raise ValueError("Ordered pair distances must be finite")
    if maximum <= 0 or keys[-1] <= 0:
        raise ValueError(
            "Non-metric stress is undefined when all pairwise distances are zero"
        )
    if stack is None:
        if "primary" in modes:
            _sort_ties(keys, values)
        stack = np.empty(len(keys), dtype=STACK)
    shift = -math.frexp(maximum)[1]
    # Match the input precision even in the unused multiplication branch.
    # Otherwise Numba promotes float32 residual products to float64.
    factor = np.float32(0) if values.dtype == np.float32 else 0.0
    if values.dtype == np.float64 and -1022 <= shift <= 1023:
        factor = math.ldexp(1.0, shift)
    result, blocks = {}, {}
    for mode in modes:
        result[mode], blocks[mode] = _fit(
            keys,
            values,
            mode == "primary",
            shift,
            factor,
            stack["weight"],
            stack["sum"],
            stack["error"],
        )
    return result, blocks


def _sort_ties(keys, values):
    """Use NumPy's in-place sort for long runs of equal original lengths."""
    changes = keys[1:] != keys[:-1]
    count = np.count_nonzero(changes)
    if count == len(keys) - 1:
        return
    if count <= len(keys) // 32:
        start = 0
        for end in np.flatnonzero(changes):
            if end > start:
                values[start : end + 1].sort()
            start = end + 1
        values[start:].sort()
        return
    _sort_short_ties(keys, values)


@njit(cache=True)
def _sort_short_ties(keys, values):
    start = 0
    while start < keys.size:
        stop = start + 1
        while stop < keys.size and keys[stop] == keys[start]:
            stop += 1
        if stop > start + 1:
            values[start:stop].sort()
        start = stop
