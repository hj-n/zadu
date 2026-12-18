"""One exact rank stream can supply two distinct tie semantics."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.backends.numpy_backend import NumpyResourceProvider


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("identical", [False, True])
def test_shared_ranks_match_standalone(monkeypatch, reverse, identical):
    rng = np.random.default_rng(42)
    x = rng.integers(-2, 3, (49, 3)).astype(float)
    y = x.copy() if identical else rng.integers(-2, 3, (49, 2)).astype(float)
    labels = np.arange(len(x)) % 4
    specs = [
        make_spec("tnc", k=4),
        make_spec("ca_tnc", k=6),
        make_spec("mrre", k=8),
        make_spec("tnc", k=3, tie_method="index"),
    ]
    if reverse:
        specs.reverse()
    expected = [ZADU([s], x, return_local=True).measure(y, labels) for s in specs]

    def redundant(*args, **kwargs):
        pytest.fail("unexpected second ranking pass")

    monkeypatch.setattr(NumpyResourceProvider, "build_rank_comparisons", redundant)
    runner = ZADU(specs, x, return_local=True)
    scores, local = runner.measure(y, labels)
    for i, (gold, points) in enumerate(expected):
        assert scores[i] == gold[0]
        np.testing.assert_equal(local[i], points[0])
    records = {r["kind"]: r for r in runner.last_run_info["resources"]}
    assert records["rank_comparisons"]["details"]["shared_with"] == "expected_tnc"
    for kind in ("rank_comparisons", "expected_tnc"):
        assert records[kind]["released"]


@pytest.mark.parametrize("kind", ["grid", "continuous", "overlap", "boundary"])
def test_partial_ranks_match_complete_order(monkeypatch, kind):
    from zadu.kernels import ranking

    rng = np.random.default_rng(42)
    n = 1031
    x = rng.integers(-4, 5, (n, 3)).astype(float)
    y = rng.normal(size=(n, 2))
    if kind == "continuous":
        x = rng.normal(size=x.shape)
    elif kind == "overlap":
        x = rng.normal(size=x.shape)
        x[:3] = [[0, 0, 0], [1, 2**-50, 0], [1, 0, 0]]
        y[:3] = 0
    elif kind == "boundary":
        y[:80] = 0
    specs = [make_spec("mrre", k=5), make_spec("tnc", k=3), make_spec("ca_tnc", k=8)]
    labels = np.arange(n) % 4
    obj = ZADU(specs, x, return_local=True)
    actual = obj.measure(y, labels)
    details = next(
        r["details"]
        for r in obj.last_run_info["resources"]
        if r["kind"] == "expected_tnc"
    )
    assert details["orig_refinement"]["selected_rows"] > 0
    if kind == "boundary":
        assert details["orig_refinement"]["histogram_rows"] > 0
    if kind == "overlap":
        assert details["orig_refinement"]["fallback_rows"] > 0
    solo = ZADU(specs[:1], x, return_local=True).measure(y)
    monkeypatch.setattr(ranking, "MAX_SELECTED", 0)
    full = ZADU(specs, x, return_local=True).measure(y, labels)
    np.testing.assert_equal(actual, full)
    np.testing.assert_equal(solo, ([full[0][0]], [full[1][0]]))


def test_dyadic_cache_matches_one_row_scratch_at_extreme_scales():
    from zadu.kernels.ranking import RankStats, rank_rows

    points = np.random.default_rng(42).integers(-4, 5, (81, 3)).astype(float) / 10
    points[:4] = [[0, 0, 0], [1, 2**-450, 0], [1, 0, 0], [2**450, 0, 0]]
    slow, fast = RankStats(), RankStats()
    for a, b in zip(
        rank_rows(points, 8, 1, slow), rank_rows(points, 8, 81, fast), strict=True
    ):
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.tied, b.tied)
    assert fast.refined_candidates == slow.refined_candidates > 0
    assert fast.dyadic_cache and not slow.dyadic_cache


@pytest.mark.parametrize("queries", [False, True])
def test_next_tile_does_not_keep_previous_distance_block(monkeypatch, queries):
    import weakref

    from zadu.kernels import ranking

    original = ranking.cdist
    previous = None

    def track(*args, **kwargs):
        nonlocal previous
        assert previous is None or previous() is None
        tile = original(*args, **kwargs)
        previous = weakref.ref(tile)
        return tile

    monkeypatch.setattr(ranking, "cdist", track)
    x = np.arange(1024, dtype=float)[:, None]
    stream = ranking.rank_queries if queries else ranking.rank_rows
    for i, item in enumerate(stream(x, 5, 64, ranking.RankStats())):
        row = item.row if queries else item
        assert len(row.indices) >= 5
        if i == 130:
            break
