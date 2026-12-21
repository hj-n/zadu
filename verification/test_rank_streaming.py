"""Numerics and scratch reuse in the shared soft-rank training kernels."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from zadu import ZADU, _rank_loss, make_spec
from zadu.engine.resources import Space

from . import (
    lcmc_loss_reference,
    mrre_loss_reference,
    nh_loss_reference,
    tnc_loss_reference,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1])
def test_successive_cutoffs_match_independent_roots(tau):
    z = np.random.default_rng(42).uniform(0, 2, 1024)
    i = 13
    z[i] = 0.0
    odds = np.exp(-z / tau)
    odds[i] = 0.0
    factor = 1.0 / odds.sum()
    out = np.empty_like(z)
    previous = np.zeros_like(z)
    z[i] = np.inf
    for r in range(1, 21):
        factor = _rank_loss._cutoff(odds, r, factor, out)
        assert factor > 0
        assert out[i] == 0 and abs(out.sum() - r) < 4e-14 * r
        assert np.all(out >= previous)
        cutoff = brentq(
            lambda t, r=r: expit((t - z) / tau).sum() - r, -5.0, 5.0, xtol=1e-14
        )
        np.testing.assert_allclose(out, expit((cutoff - z) / tau), atol=2e-13, rtol=0)
        previous[:] = out


@pytest.mark.parametrize("fast", [False, True])
def test_fallback_clears_previous_anchor(fast):
    z = np.zeros(4097)
    odds = np.ones_like(z)
    out = np.full_like(z, np.nan)
    for i in [3, 0, 2048, 4096]:
        _rank_loss._soft_top_k(z, odds, 37, i, 0.05, fast, out)
        assert out[i] == 0
        np.testing.assert_allclose(np.delete(out, i), 37 / 4096, atol=2e-14, rtol=0)


@pytest.mark.parametrize("metric", ["tnc", "ca_tnc"])
def test_compact_penalty_preserves_fractional_boundary(metric):
    # For anchor 0 ranks 2..4 straddle k. Only rank 4 has positive excess.
    # The next tied interval 5..6 has average excess 2.5.
    x = np.array([0, 1, 2, -2, 2, 3, -3, 4], dtype=float)[:, None]
    y = torch.tensor(
        np.random.default_rng(123).normal(size=(len(x), 2)), requires_grad=True
    )
    label = np.arange(len(x)) % 2 if metric == "ca_tnc" else None
    r = ZADU([make_spec(metric, k=3, tie_method="expected")], x)
    loss = r.loss(y, label=label)
    target = r._rank_target
    assert target.penalty.dtype == np.uint16
    np.testing.assert_array_equal(target.penalty[0], [0, 0, 1, 1, 1, 5, 5, 8])
    assert target.boundary[0] == 1 / 3
    expected = tnc_loss_reference.reference(
        x, y.detach().numpy(), 3, 0.05, labels=label
    )
    assert loss.item() == pytest.approx(expected.mean(), abs=2e-12, rel=0)


@pytest.mark.parametrize("metric,objective", [("lcmc", None), ("mrre", "missing")])
def test_index_prefix_uses_cached_neighbors(monkeypatch, metric, objective):
    x = np.arange(32, dtype=float)[:, None]
    y = torch.tensor(
        np.random.default_rng(123).normal(size=(len(x), 2)), requires_grad=True
    )
    r = ZADU([make_spec(metric, k=3)], x)
    original = r._resource_cache.neighbor_indices(Space.ORIGINAL).copy()

    def unexpected(*args):
        pytest.fail("the cached index-resolved prefix is sufficient")

    monkeypatch.setattr(_rank_loss, "rank_rows", unexpected)
    r.loss(y, objective=objective).backward()
    np.testing.assert_array_equal(r._rank_target.neighbors.reshape(-1, 3), original)
    np.testing.assert_array_equal(
        r._resource_cache.neighbor_indices(Space.ORIGINAL), original
    )
    assert r._rank_target.penalty.size == 0


@pytest.mark.parametrize("metric", ["tnc", "ca_tnc", "mrre", "nh", "lcmc"])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.1])
def test_directional_derivative_against_independent_loss(metric, tau):
    rng = np.random.default_rng(41)
    n, k = 31, 5
    x = rng.normal(size=(n, 4))
    coords = rng.normal(size=(n, 2))
    direction = rng.normal(size=coords.shape)
    label = np.arange(n) % 4 if metric in {"ca_tnc", "nh"} else None

    def oracle(points):
        if metric == "mrre":
            return mrre_loss_reference.reference(
                x, points, k, tau, "theoretical"
            ).mean()
        if metric == "nh":
            return nh_loss_reference.reference(points, label, k, tau)
        if metric == "lcmc":
            return lcmc_loss_reference.reference(x, points, k, tau)
        return tnc_loss_reference.reference(x, points, k, tau, labels=label).mean()

    r = ZADU([make_spec(metric, k=k)], x)
    y = torch.tensor(coords, requires_grad=True)
    loss = r.loss(y, temperature=tau, label=label)
    loss.backward()
    assert loss.item() == pytest.approx(oracle(coords), abs=2e-12, rel=0)
    h = 1e-7
    slope = (oracle(coords + h * direction) - oracle(coords - h * direction)) / (2 * h)
    assert (y.grad.numpy() * direction).sum() == pytest.approx(
        slope, abs=2e-7, rel=2e-6
    )
