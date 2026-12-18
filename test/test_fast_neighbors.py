"""Parity of accelerated exact kNN with the one-row ranking implementation."""

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.kernels import ranking


def reference(x, k):
    return np.stack([r.indices[:k] for r in ranking.rank_rows(x, len(x) - 1, 1)])


@pytest.mark.parametrize("kind", ["normal", "lattice", "uncertain", "line"])
def test_certified_tree_prefix(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(541, 1 if kind == "line" else 2))
    if kind == "lattice":
        x = rng.integers(-15, 16, x.shape).astype(float)
    if kind == "uncertain":
        x[:4] = [[0, 0], [1e-4, 2**-80], [1e-4, 0], [-1e-4, 0]]
        x[-50:] = 10
    k = 2 if kind == "uncertain" else 8
    stats = ranking.RankStats()
    ids, _ = ranking.neighbors(x, k, block_rows=39, stats=stats)
    np.testing.assert_array_equal(ids, reference(x, k))
    assert stats.tree_rows > 0
    assert stats.tree_rows + stats.tree_fallback_rows == len(x)
    if kind == "uncertain":
        assert ids[0].tolist() == [2, 3]
        assert stats.tree_fallback_rows >= 51
        assert stats.boundary_tie_rows >= 50


@pytest.mark.parametrize("grid", [True, False])
def test_high_dimensional_prefix(grid):
    rng = np.random.default_rng(13)
    x = rng.integers(-(2**22), 2**22, (687, 32)).astype(float)
    if not grid:
        x /= 7
    x[:8] = x[8]
    x[9:12] = -x[8]
    x[12] = 0
    if not grid:
        x[9, 0] = np.nextafter(x[9, 0], np.inf)
    stats = ranking.RankStats()
    ids, _ = ranking.neighbors(x, 7, block_rows=173, stats=stats)
    np.testing.assert_array_equal(ids, reference(x, 7))
    assert stats.grid_gram == grid
    assert stats.symmetric_tiles == (not grid)
    assert stats.sampled_rows == len(x)
    assert stats.boundary_tie_rows > 0


def test_tiny_budget_extremes_and_full_ranking_skip_shortcuts():
    x = np.arange(1026, dtype=float).reshape(-1, 2)
    for k, block, full in [(5, 1, False), (512, 96, True)]:
        stats = ranking.RankStats()
        ids, ranks = ranking.neighbors(
            x, k, block_rows=block, with_ranking=full, stats=stats
        )
        np.testing.assert_array_equal(ids, reference(x, k))
        assert not stats.tree_rows
        if full:
            assert np.all(np.take_along_axis(ranks, ids, axis=1) == np.arange(1, k + 1))
    x[0, 0] = 2**451
    assert ranking._guard(x) is None


def test_mixed_requests_share_certified_prefixes():
    rng = np.random.default_rng(8)
    x = rng.integers(0, 16, (602, 32)).astype(float)
    y = rng.normal(size=(len(x), 2))
    spec = [make_spec("lcmc", k=8), make_spec("topo", k=12), make_spec("nd", k=5)]
    obj = ZADU(spec, x, execution=ExecutionConfig(backend="numpy"))
    scores = obj.measure(y)
    resources = [
        r for r in obj.last_run_info["resources"] if r["kind"] in {"knn", "stable_knn"}
    ]
    assert len(resources) == 2
    assert all(r["k"] == 12 and len(r["consumers"]) >= 2 for r in resources)
    assert any(r["details"]["grid_gram"] for r in resources)
    assert any(r["details"]["tree_rows"] > 0 for r in resources)
    assert scores == [ZADU([s], x).measure(y)[0] for s in spec]


def test_stride_with_only_distant_points_and_exact_cutoff_ties():
    x = np.zeros((640, 8))
    # The stride for k=4 is 8. Bias every sampled point away from the anchor.
    x[8::8] = 100
    x[1:, 0] += np.arange(639) % 17
    row = next(ranking.rank_rows(x, 4, 64))
    d = (x[1:].astype(np.int64) ** 2).sum(axis=1)
    expected = np.argsort(d, kind="stable")
    expected = expected[d[expected] <= d[expected[3]]]
    assert len(expected) > 4
    np.testing.assert_array_equal(row.indices, expected + 1)
    np.testing.assert_array_equal(row.tied, np.diff(d[expected]) == 0)


def test_one_sided_sample_is_only_a_bound():
    x = np.random.default_rng(42).integers(-128, 128, (640, 32)).astype(float)
    x[0] = 0
    x[1:8] = -1
    ids, _ = ranking.neighbors(x, 4, block_rows=32)
    a = x.astype(np.int64)
    d = np.stack([((a - row) ** 2).sum(axis=1) for row in a])
    np.fill_diagonal(d, np.iinfo(d.dtype).max)
    np.testing.assert_array_equal(ids, np.argsort(d, axis=1, kind="stable")[:, :4])


@pytest.mark.parametrize("kind", ["normal", "lattice", "uncertain"])
def test_batched_small_rows_match_full_order(kind):
    x = np.random.default_rng(42).normal(size=(179, 9))
    if kind == "lattice":
        x = np.rint(x)
    if kind == "uncertain":
        x[:12] = 0
        x[12:15] = 1
        x[12, 0] = np.nextafter(1.0, 0.0)
    stats = ranking.RankStats()
    ids, _ = ranking.neighbors(x, 8, block_rows=39, stats=stats)
    np.testing.assert_array_equal(ids, reference(x, 8))
    assert stats.batch_rows + stats.batch_fallback_rows == len(x)
    if kind == "normal":
        assert stats.batch_rows == len(x)
    else:
        assert stats.batch_fallback_rows > 0
