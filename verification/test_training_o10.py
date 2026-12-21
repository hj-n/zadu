"""Regression cases for threaded training and MRRE cutoff initialization."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from zadu import _nd_loss as nd
from zadu import _nm_stress_loss as nm
from zadu import _rank_loss as rank
from zadu import _srho_loss as srho
from zadu._pair_cpu import cpu_pool


@pytest.mark.parametrize("workers", [2, 3, 4])
@pytest.mark.parametrize("distribution", ["ties", "skew", "continuous"])
def test_stable_parallel_order(workers, distribution):
    rng = np.random.default_rng(42)
    d = rng.random(132007)
    if distribution == "ties":
        d = np.round(d, 2)
        d[::17] = np.nextafter(0.5, 1.0)
    if distribution == "skew":
        d[0] = 1e80
        d[1] = 1e40
    idx, values = srho._order(d, workers)
    np.testing.assert_array_equal(idx, np.argsort(d, kind="stable"))
    np.testing.assert_array_equal(values, d[idx])


@pytest.mark.parametrize("primary", [True, False])
@pytest.mark.parametrize("mode", ["random", "feasible", "partial", "large_tie"])
def test_complete_tie_groups(primary, mode):
    rng = np.random.default_rng(213)
    keys = np.repeat(np.arange(1001, dtype=float), 11)
    vals = rng.uniform(size=len(keys))
    if mode == "feasible":
        vals = keys.copy()
    if mode == "partial":
        vals[:4004] = keys[:4004]
    if mode == "large_tie":
        keys[100:9000] = keys[100]
    ids = rng.permutation(len(keys)).astype(np.int32)
    reference = nm._fit_ordered(keys, vals.copy(), ids.copy(), primary, 1)
    actual = nm._fit_ordered(keys, vals.copy(), ids.copy(), primary, 4)
    np.testing.assert_allclose(actual, reference, atol=2e-15, rtol=0.0)
    if mode == "feasible":
        np.testing.assert_array_equal(actual[ids], vals)


@pytest.mark.parametrize("offset", [0.0, np.spacing(1.0), 1e-10, -1e-10])
def test_nd_active_sign(offset):
    target = np.zeros((69, 69))
    target[0, 1] = target[1, 0] = 1.0 + offset
    gram = np.eye(len(target))
    gram[2, 3] = gram[3, 2] = 1.0
    reference = target - gram
    np.fill_diagonal(reference, 0.0)
    expected = nd._select_residual(reference)
    result = nd._active_residual(target, gram, cpu_pool(4), 4)
    assert result == pytest.approx(expected, rel=1e-14)
    np.testing.assert_array_equal(gram, reference)


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1])
def test_mrre_all_candidates_and_derivatives(tau):
    n, k = 1031, 10
    rng = np.random.default_rng(124)
    z = rng.uniform(0, 2, n)
    z[0] = np.inf
    odds = np.exp(-z / tau)
    ranks = rng.permutation(n).astype(np.int32)
    gradient = np.zeros(n)
    buffers = [np.empty(n) for _ in range(4)]
    value = rank._false(z, odds, 0, k, tau, True, ranks, gradient, *buffers)
    previous = np.zeros(n)
    expected = 0.0
    grad = np.zeros(n)
    for r in range(1, k + 1):
        root = brentq(
            lambda t, r=r: expit((t - z) / tau).sum() - r, -5.0, 5.0, xtol=1e-14
        )
        p = expit((root - z) / tau)
        cost = np.abs(ranks - r) / r
        expected += (p - previous) @ cost
        if r < k:
            cost -= np.abs(ranks - r - 1) / (r + 1)
        w = p * (1 - p)
        grad += w * ((w @ cost) / w.sum() - cost) / tau
        previous = p
    np.testing.assert_allclose(value, expected, rtol=2e-12)
    np.testing.assert_allclose(gradient, grad, atol=1e-10, rtol=2e-12)


def test_failed_mrre_guess_writes_no_derivative():
    n = 256
    current, previous, grad, cost = np.zeros((4, n))
    result = rank._slot(
        current, previous, np.arange(n), 1, 10, 0.05, grad, cost, np.ones(n), 1.0
    )
    assert result == (0.0, 0.0)
    np.testing.assert_array_equal(grad, 0.0)
