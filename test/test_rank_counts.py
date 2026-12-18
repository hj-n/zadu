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


@pytest.mark.parametrize("k", [1, 5, 20, 64])
def test_short_prefix_keeps_stable_internal_ties_and_skips_self(k):
    rng = np.random.default_rng(815)
    values = rng.permutation(1200).astype(float)
    values[values < k] = 0
    values[values == 100] = np.inf
    ids, tied = ranking._short_prefix(values, k, 1.0)
    np.testing.assert_array_equal(ids, np.argsort(values, kind="stable")[:k])
    assert tied.all()
    # One more equal entry makes truncation unsafe.
    values[values == k] = 0
    assert ranking._short_prefix(values, k, 1.0) is None


def test_short_prefix_declines_ambiguous_or_adversarial_rows():
    values = np.arange(1, 1026, dtype=float)
    values[5] = np.nextafter(values[4], np.inf)
    guard = 1.0 + 1e-14
    assert ranking._short_prefix(values, 5, guard) is None
    assert ranking._short_prefix(values, 20, guard) is None
    assert ranking._short_prefix(values[::-1].copy(), 5, guard) is None


@pytest.mark.parametrize("width", [0, 3, 20])
@pytest.mark.parametrize("limit", [0, 2048])
def test_grid_counts_recover_zero_ties_and_index_order(width, limit):
    values = np.arange(1024, dtype=float) % 17
    values[1] = np.inf
    values[2] = 2.0**53
    ids = np.arange(0, 340, 17, dtype=np.intp)[::-1].copy()
    values[ids[::2]] = limit
    ranks, low, high = ranking._grid_counts(values, ids, width, limit)
    expected = np.argsort(np.argsort(values, kind="stable")) + 1
    np.testing.assert_equal(ranks, expected[ids[:width]])
    np.testing.assert_equal(low, [1 + (values < values[j]).sum() for j in ids])
    np.testing.assert_equal(high, [(values <= values[j]).sum() for j in ids])


def test_fast_shared_ranks_match_complete_order_at_multiple_cutoffs(monkeypatch):
    rng = np.random.default_rng(922)
    x = rng.integers(0, 10, (1031, 16)).astype(float)
    y = rng.normal(size=(len(x), 2))
    labels = np.where(np.arange(len(x)) % 3, "left", "right")
    specs = [make_spec("tnc", k=k) for k in (1, 20)] + [
        make_spec("ca_tnc", k=5),
        make_spec("ca_tnc", k=20),
        make_spec("mrre", k=16),
    ]
    runner = ZADU(specs, x, return_local=True)
    actual = runner.measure(y, labels)
    stats = next(
        r["details"]["orig_refinement"]
        for r in runner.last_run_info["resources"]
        if r["kind"] == "expected_tnc"
    )
    if not ranking.config.DISABLE_JIT:
        assert stats["insertion_rows"] and stats["histogram_rows"]
    monkeypatch.setattr(ranking, "MAX_SELECTED", 0)
    monkeypatch.setattr(ranking.config, "DISABLE_JIT", True)
    full = ZADU(specs, x, return_local=True).measure(y, labels)
    np.testing.assert_equal(actual, full)


def test_packed_counts_preserve_zero_order_and_largest_uncertainty_band():
    values = np.arange(1024, dtype=float)
    values[0] = np.inf
    values[[8, 60]] = 0
    ids = np.array([60, 8, *range(10, 22)], dtype=np.intp)
    guard = 1.0 + 1e-14
    packed = ranking._candidate_values(values, ids, guard)
    np.testing.assert_array_equal(packed, values[values <= 21 * guard])
    ranks, low, high = ranking._selected_counts(values, ids, guard, len(ids), True)
    np.testing.assert_array_equal(
        ranks, np.argsort(np.argsort(values, kind="stable"))[ids] + 1
    )
    np.testing.assert_array_equal(low, [1 + (values < v).sum() for v in values[ids]])
    np.testing.assert_array_equal(high, [(values <= v).sum() for v in values[ids]])
    # An unqueried point just above the largest requested value must
    # trigger exact refinement even if none of the sampled points see it.
    values[999] = np.nextafter(21.0, np.inf)
    assert ranking._selected_counts(values, ids, guard, len(ids), True) is None


@pytest.mark.parametrize("target_crosses", [False, True])
def test_one_sided_cutoff_matches_joint_expectation(target_crosses):
    from zadu.kernels import tnc

    # Tie at ranks 2 through 4 with two places remaining.
    ids = np.arange(6, dtype=np.intp)
    tied = np.zeros(5, dtype=bool)
    if target_crosses:
        tied[1:3] = True
        low = high = np.array([6, 1, 4, 5, 3, 2])
    else:
        low = np.array([6, 2, 2, 2, 1, 5])
        high = np.array([6, 4, 4, 4, 1, 5])
    row = ranking.RankRow(ids, tied)
    for mask in (ids % 2 == 0, ids % 2 == 1, ids < 0):
        expected = tnc._direction((low, high), row, 3, tnc._joint, mask, True)
        assert tnc._single_boundary(ids, tied, low, high, 3, mask) == expected
    if target_crosses:
        # Membership and a nontrivial base rank can depend on the same priority.
        low = np.array([6, 1, 4, 4, 3, 2])
        high = np.array([6, 1, 5, 5, 3, 2])
        assert tnc._single_boundary(ids, tied, low, high, 3, ids >= 0) is None


def test_grid_histogram_limit_includes_endpoint_and_rejects_larger_keys():
    values = np.arange(1024, dtype=float)
    ids = np.arange(20, dtype=np.intp)
    values[1] = 2 * len(values)
    result = ranking._grid_counts(values, ids, 5)
    np.testing.assert_equal(result, ranking._grid_counts(values, ids, 5, 2048))
    values[1] += 1
    assert ranking._grid_counts(values, ids, 5) is None
