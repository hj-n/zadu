"""Cross-check accelerated training on changing coordinates and exact ties."""

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from zadu import ZADU, _nd_loss, _srho_loss, _topo_loss, make_spec
from zadu._pair_cpu import row_blocks
from zadu.kernels import gap
from zadu.measures.utils.knn import knn

from .nd_loss_reference import shared

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("m", ["directed", "undirected"])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.8])
def test_shared_neighbor_graph(m, tau):
    points = np.random.default_rng(42).standard_normal((29, 3))
    points[11] = points[7]
    with ThreadPoolExecutor(3) as pool:
        a, b = _nd_loss._adjacency(points, 7, tau, m == "undirected", pool, 3)
    np.testing.assert_array_equal(a.diagonal(), 0)
    np.testing.assert_allclose(a.sum(1), 7, rtol=3e-14)
    gram = b @ b.T
    np.fill_diagonal(gram, 0)
    np.testing.assert_allclose(gram, shared(points, 7, tau, m), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("width", [0.25, 0.75, 4.0, 100.0])
def test_clipped_windows_cross_worker_boundaries(width):
    # Include gaps, tied runs, and exact endpoints on both sides.
    d = np.repeat([0.0, 0.25, 0.5, 0.75, 4.0, 10.0, 10.25], [5, 13, 6, 2, 7, 9, 3])
    upstream = np.random.default_rng(23).standard_normal(len(d))
    ranks = np.empty_like(d)
    weights = np.empty_like(d)
    bounds = np.empty((len(d), 2), dtype=np.int32)
    with ThreadPoolExecutor(4) as pool:
        row_blocks(pool, 4, len(d), _srho_loss._rank_range, d, width, ranks, bounds)
        row_blocks(
            pool, 4, len(d), _srho_loss._weight_range, bounds, width, upstream, weights
        )
    delta = d[:, None] - d[None, :]
    active = np.abs(delta) < width
    np.testing.assert_allclose(
        ranks, np.clip(delta / width, -1, 1).sum(axis=1), atol=1e-13
    )
    expected = (active.sum(1) * upstream - active @ upstream) / width
    np.testing.assert_allclose(weights, expected, atol=1e-13)


def test_midrank_cache_is_read_only(monkeypatch):
    x = np.arange(128, dtype=float)[:, None]
    r = ZADU([make_spec("srho")], x)
    order = r._resource_cache.original_pair_order()
    saved = order.sorted_ranks.copy()

    def unexpected(*args):
        pytest.fail("the resident pair order already contains the original ranks")

    monkeypatch.setattr(_srho_loss.pair_ranks, "ranks", unexpected)
    y = torch.tensor(
        np.random.default_rng(7).normal(size=(len(x), 2)), requires_grad=True
    )
    r.loss(y).backward()
    np.testing.assert_array_equal(order.sorted_ranks, saved)
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("metric", ["srho", "nd"])
def test_worker_count_gradient_parity(monkeypatch, metric):
    n = 712
    rng = np.random.default_rng(93)
    x = rng.normal(size=(n, 4))
    runner = ZADU([make_spec(metric)], x)
    y = torch.tensor(rng.normal(size=(n, 2)), requires_grad=True)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    reference = runner.loss(y)
    (expected,) = torch.autograd.grad(reference, y)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    other = runner.loss(y)
    (grad,) = torch.autograd.grad(other, y)
    torch.testing.assert_close(other, reference, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(grad, expected, atol=1e-11, rtol=1e-9)


@pytest.mark.parametrize("objective", ["fixed", "soft"])
def test_recertify_faces_and_areas_after_motion(objective):
    rng = np.random.default_rng(44)
    x = rng.standard_normal((130, 5))
    y = rng.standard_normal((len(x), 2))
    runner = ZADU([make_spec("gi")], x)
    runner.loss(torch.tensor(y), objective=objective)
    cache = runner._gi_target
    for new in [
        y + 1e-9 * rng.normal(size=y.shape),
        y[:, ::-1].copy(),
        rng.normal(size=y.shape),
    ]:
        points = torch.tensor(new, requires_grad=True)
        a = runner.loss(points, objective=objective)
        b = ZADU([make_spec("gi")], x).loss(points, objective=objective)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(
            torch.autograd.grad(a, points)[0],
            torch.autograd.grad(b, points)[0],
            rtol=1e-10,
            atol=1e-11,
        )
        assert not hasattr(pickle.loads(pickle.dumps(runner)), "_gi_target")
    assert runner._gi_target is not cache


def test_reuse_rejects_an_illegal_diagonal_and_resolves_cocircular_ties():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    previous = None
    for h in (1.001, 0.999, 1.0, 1.001):
        x[2, 1] = h
        cached, shares = gap.triangulate(x, previous=previous)
        fresh, expected = gap.triangulate(x)
        np.testing.assert_array_equal(cached, fresh)
        np.testing.assert_array_equal(shares, expected)
        previous = cached


@pytest.mark.parametrize("k", [1, 10, 32])
@pytest.mark.parametrize("scale", [1.0, 2.0**-200, 2.0**200])
def test_sweep_matches_certified_neighbors(k, scale):
    y = np.random.default_rng(17).normal(size=(1024, 2)) * scale
    # Nearly indistinguishable distances and exact ties force refinement.
    y[:4] = (
        np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, np.nextafter(1.0, 2.0)]])
        * scale
    )
    y[10] = y[11]
    for points in (y, np.ascontiguousarray(y[:, ::-1])):
        np.testing.assert_array_equal(
            _topo_loss._neighbors(points, k, 4), knn(points, k)
        )


def test_sweep_on_grid_with_many_ties():
    y = np.indices((17, 17)).reshape(2, -1).T.astype(float).copy()
    np.testing.assert_array_equal(_topo_loss._neighbors(y, 10, 4), knn(y, 10))
