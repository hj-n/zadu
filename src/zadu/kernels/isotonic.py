"""Weighted pool-adjacent-violators fit for Kruskal's Stress-1."""

import math

import numpy as np
from numba import njit

# Reuse the same stack for both tie policies, including on disk.
STACK = np.dtype([("weight", np.int64), ("sum", np.float64), ("error", np.float64)])


@njit
def _add(total, value, error):
    """Compensated addition for nonnegative distances or squared lengths."""
    updated = total + value
    if total >= value:
        error += (total - updated) + value
    else:
        error += (value - updated) + total
    return updated, error


@njit
def _fit(keys, values, primary, shift, weights, sums, errors):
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
        return 0.0, blocks

    top = start = 0
    while start < keys.size:
        stop = start + 1
        total = math.ldexp(values[start], shift)
        correction = 0.0
        # Primary starts with individual observations sorted by (u, v).
        # Secondary starts with one weighted block per exact u.
        if not primary:
            while stop < keys.size and keys[stop] == keys[start]:
                total, correction = _add(
                    total, math.ldexp(values[stop], shift), correction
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

    # Read each observed length again. Subtracting pooled sums of squares
    # can erase a small residual or manufacture one for a perfect fit.
    start = 0
    energy = energy_err = loss = loss_err = peak = 0.0
    for block in range(top):
        stop = start + weights[block]
        level = (sums[block] + errors[block]) / weights[block]
        # For identical observations the fitted level is that exact value.
        # Rounding the sum and then dividing can move it by one ulp.
        if stop > start + 1 and values[start] == values[stop - 1]:
            for j in range(start + 1, stop):
                if values[j] != values[start]:
                    break
            else:
                level = math.ldexp(values[start], shift)
        for i in range(start, stop):
            v = math.ldexp(values[i], shift)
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
    result, blocks = {}, {}
    for mode in modes:
        result[mode], blocks[mode] = _fit(
            keys,
            values,
            mode == "primary",
            shift,
            stack["weight"],
            stack["sum"],
            stack["error"],
        )
    return result, blocks


@njit
def _sort_ties(keys, values):
    """Refine the cached original order only where it has ties."""
    start = 0
    while start < keys.size:
        stop = start + 1
        while stop < keys.size and keys[stop] == keys[start]:
            stop += 1
        if stop > start + 1:
            values[start:stop].sort()
        start = stop
