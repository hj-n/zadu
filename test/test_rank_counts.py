"""Cross-space counts must match exact full ranks, including ties at k."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.kernels import ranking


@pytest.mark.parametrize("kind", ["grid", "continuous", "ties", "uncertain"])
@pytest.mark.parametrize("prefix", [True, False])
def test_query_matches_complete_order(kind, prefix):
    rng = np.random.default_rng(413)
    x = rng.normal(size=(1041, 16))
    if kind == "grid":
        x = rng.integers(-20, 21, size=x.shape).astype(float)
    if kind == "ties":
        x[:12] = x[0]
    if kind == "uncertain":
        x[:3] = 0
        x[1:3, 0] = 1
        x[1, 1] = 2.0**-50
    stats = ranking.RankStats()
    stream = ranking.rank_queries(x, 50, 37, stats, prefix=prefix)
    reference = ranking.rank_rows(x, len(x) - 1, 1)
    for i, (q, row) in enumerate(zip(stream, reference, strict=True)):
        if prefix:
            np.testing.assert_equal(q.row.indices[:50], row.indices[:50])
        else:
            assert q.row is None
        ids = np.arange(1, 51) if not i else row.indices[:50][::-1].copy()
        ids = ids.astype(np.int32)
        inverse = row.inverse(len(x))
        low, high = row.intervals()
        positions = inverse[ids]
        ranks, lo, hi = q.lookup(ids, 7)
        np.testing.assert_equal(ranks, positions[:7])
        np.testing.assert_equal(lo, low[positions - 1])
        np.testing.assert_equal(hi, high[positions - 1])
        np.testing.assert_equal(q.lookup(ids, 50, intervals=False)[0], positions)
        if i == 40:
            break
    assert stats.grid_gram == (kind == "grid")
    assert stats.selected_rows > 0
    if kind == "uncertain":
        assert stats.fallback_rows > 0


def test_wide_shared_requests_and_complete_boundary_ties(monkeypatch):
    x = np.random.default_rng(141).integers(-4, 5, (1051, 12)).astype(float)
    y = np.random.default_rng(29).normal(size=(len(x), 2))
    y[:90] = 0
    labels = np.arange(len(x)) % 5
    specs = [
        make_spec("tnc", k=3),
        make_spec("ca_tnc", k=50),
        make_spec("mrre", k=20),
        make_spec("tnc", k=20, tie_method="index"),
    ]
    runner = ZADU(specs, x, return_local=True)
    actual = runner.measure(y, labels)
    details = next(
        r["details"]
        for r in runner.last_run_info["resources"]
        if r["kind"] == "expected_tnc"
    )
    assert details["orig_refinement"]["grid_gram"]
    monkeypatch.setattr(ranking, "MAX_SELECTED", 0)
    full = ZADU(specs, x, return_local=True).measure(y, labels)
    np.testing.assert_equal(actual, full)


def test_ties_away_from_cutoff_keep_fractional_class_penalties():
    from zadu.kernels.tnc import expected_penalties

    # From anchor 0, the two tied pairs trade ranks 1-2 and 3-4.
    # Each misplaced point has expected excess (3+4)/2 - 2 = 1.5.
    x = np.array([0.0, 1.0, -1.0, 2.0, -2.0])[:, None]
    y = np.array([0.0, 2.0, -2.0, 1.0, -1.0])[:, None]
    labels = np.array([0, 0, 1, 0, 1])
    penalties = expected_penalties(x, y, (1, 2), ca_ks=(2,), labels=labels)
    np.testing.assert_equal(penalties[1, :, 0], [3.0, 3.0])
    np.testing.assert_equal(penalties[2, :, 0], [1.5, 1.5])


def test_jit_and_numpy_counts_agree_on_tie_intervals(monkeypatch):
    x = np.arange(1024, dtype=float)[:, None] / 128
    x[1:4] = 0
    q = next(ranking.rank_queries(x, 6, 32, ranking.RankStats()))
    ids = np.array([3, 5, 1, 4], dtype=np.int32)
    result = q.lookup(ids, 3)
    np.testing.assert_equal(
        result, (np.array([3, 5, 1]), np.array([1, 5, 1, 4]), np.array([3, 5, 3, 4]))
    )
    monkeypatch.setattr(ranking.config, "DISABLE_JIT", 1)
    np.testing.assert_equal(q.lookup(ids, 3), result)
