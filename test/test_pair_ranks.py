"""Global pair ranks use the actual distance even when the sort key collides."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr

from zadu import ZADU, make_spec
from zadu.kernels import pair_ranks


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "kind", ["grid", "sparse", "constant", "signed_zero", "continuous", "collision"]
)
def test_sorted_midranks_match_scipy(dtype, kind):
    rng = np.random.default_rng(42)
    a = rng.normal(size=70000).astype(dtype)
    a = np.abs(a)
    if kind == "grid":
        a = np.sqrt(rng.integers(0, 65535, len(a)).astype(dtype))
    elif kind == "sparse":
        a[0] = a[-1]
    elif kind == "constant":
        a.fill(2)
    elif kind == "signed_zero":
        a[:4] = [-0.0, 0.0, 0.0, -0.0]
    elif kind == "collision":
        a.fill(1)
        a[-2] = np.nextafter(dtype(1), dtype(2))
    original = a.copy()
    a.flags.writeable = False
    ids, values, method = pair_ranks.order(a)
    if kind == "grid":
        assert method == "verified_uint16"
    if kind == "collision":
        assert method != "verified_uint16"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(values, a[ids])
    np.testing.assert_array_equal(pair_ranks.midranks(values), rankdata(a)[ids])
    np.testing.assert_array_equal(pair_ranks.ranks(a), rankdata(a))
    np.testing.assert_array_equal(a, original)


def test_one_order_per_space_and_reuse_across_embeddings(monkeypatch):
    x = np.arange(400.0).reshape(400, 1) % 31
    y = np.random.default_rng(42).normal(size=(400, 2))
    specs = [
        make_spec("srho"),
        make_spec("nm_stress"),
        make_spec("nm_stress", ties="primary"),
    ]
    calls = []
    order = pair_ranks.order

    def track(distances):
        calls.append(len(distances))
        return order(distances)

    monkeypatch.setattr(pair_ranks, "order", track)
    runner = ZADU(specs, x)
    a = runner.measure(y)
    assert len(calls) == 2
    assert runner.measure(y) == a
    assert len(calls) == 3
    # Sorting within a tie for primary stress must not change which
    # embedded length corresponds to each pair in the Spearman calculation.
    assert a[0]["spearman_rho"] == pytest.approx(
        spearmanr(pdist(x), pdist(y)).statistic, abs=1e-14, rel=0
    )
    for spec, result in zip(specs[1:], a[1:], strict=True):
        assert result == pytest.approx(ZADU([spec], x).measure(y)[0], abs=1e-14, rel=0)
    records = {r["kind"]: r["details"] for r in runner.last_run_info["resources"]}
    assert records["pair_order"]["ordering"] == "verified_uint16"
    assert records["ordered_pair_statistics"]["ordering_reused"]


def test_unsigned_order_respects_subnormals_and_full_float_range():
    a = np.linspace(0.0, 1.0, 65536)
    a[:5] = [
        np.finfo(float).max,
        0.0,
        np.nextafter(0.0, 1.0),
        1.0,
        np.nextafter(1.0, 2.0),
    ]
    a = a[::-1]
    ids, values, method = pair_ranks.order(a)
    assert method == "unsigned_bits"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(pair_ranks.midranks(values), rankdata(a)[ids])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bucket_order_preserves_collisions_and_exact_ties(dtype):
    rng = np.random.default_rng(42)
    a = rng.uniform(0.0, 7.0, 530000).astype(dtype)
    # Distinct distances in one bucket must not become a tie.
    a[:6] = [1, np.nextafter(dtype(1), dtype(2)), 1, 0, 7, 7]
    a[::901] = 3
    a = a[::-1].copy()
    a.flags.writeable = False
    ids, values, method = pair_ranks.order(a)
    np.testing.assert_array_equal(values, a[ids])
    if not pair_ranks.config.DISABLE_JIT:
        assert method == "verified_buckets"
        np.testing.assert_array_equal(ids, np.argsort(a, kind="stable"))
    np.testing.assert_array_equal(pair_ranks.ranks(a), rankdata(a))


def test_bucket_overload_returns_to_exact_sort():
    # The outlier puts all other values in one bucket in reverse order.
    a = np.linspace(2.0, 1.0, 530000)
    a[-1] = 1e100
    ids, values, method = pair_ranks.order(a)
    assert method == "unsigned_bits"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(a[ids], values)


def test_bucket_extreme_range_and_constant_distances():
    tiny = np.nextafter(0.0, 1.0)
    a = np.linspace(0.0, 1.0, 530000)
    a[0], a[1] = tiny, np.finfo(float).max
    for v in (a, np.full_like(a, 2.5), np.resize([tiny, tiny * 2], len(a))):
        with np.errstate(over="raise", invalid="raise", under="raise"):
            ids, values, _ = pair_ranks.order(v)
        np.testing.assert_array_equal(values, np.sort(v))
        np.testing.assert_array_equal(v[ids], values)


def test_condensed_grid_preserves_scipy_pair_order_and_length(monkeypatch):
    x = np.random.default_rng(42).integers(-(2**23), 2**23, (1031, 32)).astype(float)
    x[:2] = 2**23
    x[-1] = -(2**23)
    reference = pdist(x)
    non_grid = x.copy()
    non_grid[-1, 0] += 0.125
    outside = x.copy()
    outside[1, 0] += 1
    for other in (non_grid, outside, x[:, ::-1]):
        np.testing.assert_array_equal(pair_ranks.condensed(other), pdist(other))

    def unexpected(*args):
        pytest.fail("an exact grid does not need the general pdist path")

    monkeypatch.setattr(pair_ranks, "pdist", unexpected)
    np.testing.assert_array_equal(pair_ranks.condensed(x), reference)


def test_runner_reuses_order_with_bucket_collisions():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(1026, 8))
    x[:3] = 0
    y = rng.normal(size=(len(x), 2))
    y[0] = y[1]
    specs = [make_spec("srho"), make_spec("nm_stress")]
    z = ZADU(specs, x)
    result = z.measure(y)
    assert result[0]["spearman_rho"] == pytest.approx(
        spearmanr(pdist(x), pdist(y)).statistic, abs=1e-14, rel=0
    )
    assert result[1] == ZADU(specs[1:], x).measure(y)[0]
    original = next(
        r for r in z.last_run_info["resources"] if r["kind"] == "pair_order"
    )
    if not pair_ranks.config.DISABLE_JIT:
        assert original["details"]["ordering"] == "verified_buckets"
    else:
        assert original["details"]["ordering"] == "unsigned_bits"
    assert original["consumer_count"] == 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_counting_sort_and_private_gather(dtype):
    rng = np.random.default_rng(128)
    # sqrt(65535) rounds above the eligibility bound in float32.
    high = 65534 if dtype == np.float32 else 65535
    keys = rng.integers(0, high + 1, size=530000)
    keys[:4] = [0, high, 0, high]
    a = np.sqrt(keys.astype(dtype))
    a.flags.writeable = False
    ids, values, method = pair_ranks.order(a)
    assert method == "verified_uint16"
    np.testing.assert_array_equal(ids, np.argsort(a, kind="stable"))
    np.testing.assert_array_equal(values, a[ids])
    v = rng.random(len(a)).astype(dtype)
    v.flags.writeable = False
    gathered = pair_ranks.gather(v, ids.astype(np.int32))
    assert gathered.flags.writeable and not np.shares_memory(gathered, v)
    np.testing.assert_array_equal(gathered, v[ids])


def test_large_counting_sort_refuses_unsorted_key_collision():
    a = np.ones(524288)
    a[-2] = np.nextafter(1.0, 2.0)
    ids, values, method = pair_ranks.order(a)
    assert method != "verified_uint16"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(values, a[ids])


def test_integer_subtotals_preserve_midrank_products(monkeypatch):
    from zadu.kernels import spearman

    rng = np.random.default_rng(137)
    x, y = (rankdata(rng.integers(0, 953, size=530000)) for _ in range(2))
    actual = list(spearman._products(x, y))
    monkeypatch.setattr(spearman.config, "DISABLE_JIT", True)
    assert actual == list(spearman._products(x, y))


def test_float32_rounded_above_key_range_uses_general_order():
    a = np.linspace(0, 255, 524288, dtype=np.float32)
    a[-1] = np.sqrt(np.float32(65535))
    ids, values, method = pair_ranks.order(a)
    assert method != "verified_uint16"
    np.testing.assert_array_equal(values, a[ids])
    np.testing.assert_array_equal(values, a)


def test_shared_condensed_grid_preserves_pair_scores_and_cache(monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.integers(-16, 17, (1031, 32)).astype(float)
    x[:8] = x[8]
    y = rng.normal(size=(len(x), 2))
    specs = [
        make_spec(name) for name in ("pr", "stress", "sn_stress", "srho", "nm_stress")
    ]
    with monkeypatch.context() as patch:
        patch.setattr(pair_ranks, "can_use_grid_tiles", lambda points: False)
        expected = ZADU(specs, x).measure(y)

    runner = ZADU(specs, x)
    assert runner.measure(y) == expected
    assert runner.measure(y) == expected
    records = runner.last_run_info["resources"]
    original, embedded = [r for r in records if r["kind"] == "condensed_pairs"]
    assert original["reused"] and original["consumer_count"] == 5
    assert original["provider"] == "numpy"
    assert original["details"]["distance_method"] == "integer_grid"
    assert original["details"]["block_rows"] == 128
    assert embedded["details"]["distance_method"] == "pdist"


@pytest.mark.parametrize("rows", [31, 32, 63])
def test_condensed_grid_respects_pair_scratch_budget(rows):
    from zadu import ExecutionConfig

    n = 1032
    rng = np.random.default_rng(42)
    x = rng.integers(-16, 17, (n, 16)).astype(float)
    y = rng.normal(size=(n, 2))
    scratch = 8 * n * (rows + 1)
    budget = 8 * n * (n - 1) + scratch
    runner = ZADU([make_spec("pr")], x, execution=ExecutionConfig(memory_budget=budget))
    runner.measure(y)
    info = runner.last_run_info
    assert info["planned_peak_bytes"] <= budget
    assert info["pair_strategy"] == "condensed"
    details = next(r["details"] for r in info["resources"] if r["space"] == "orig")
    if rows < 32:
        assert details["distance_method"] == "pdist"
    else:
        assert details["distance_method"] == "integer_grid"
        assert details["block_rows"] == rows
        assert details["working_bytes"] == scratch
        values, height = pair_ranks.grid_condensed(x, scratch)
        assert height == rows
        np.testing.assert_array_equal(values, pdist(x))


@pytest.mark.parametrize("kind", ["buckets", "grid", "overload", "signed_zero"])
def test_paired_distance_sort_preserves_exact_spearman_products(kind):
    from zadu.kernels import spearman

    rng = np.random.default_rng(7)
    n = 524289
    x = rankdata(rng.integers(0, 256, n))
    y = rng.random(n)
    if kind == "buckets":
        # The largest tie crosses product blocks. Adjacent unequal
        # floats in a shared bucket must still have distinct ranks.
        y[::3] = 0.5
        y[1] = np.nextafter(0.5, 1)
    elif kind == "grid":
        y = np.sqrt(rng.integers(0, 65536, n).astype(float))
    elif kind == "overload":
        y = np.linspace(2.0, 1.0, n)
        y[-1] = 1e100
    else:
        y[:2] = [-0.0, 0.0]
    x.flags.writeable = y.flags.writeable = False
    expected = spearman.correlation(x, rankdata(y))
    aligned, values, method = pair_ranks.order(y, paired=x)
    if kind == "buckets" and not pair_ranks.config.DISABLE_JIT:
        assert method == "verified_buckets"
        np.testing.assert_array_equal(aligned, x[np.argsort(y, kind="stable")])
    assert not np.shares_memory(aligned, x)
    assert not np.shares_memory(values, y)
    np.testing.assert_array_equal(values, np.sort(y))
    assert spearman.ordered_correlation(x, y) == expected


def test_private_midrank_storage_handles_first_and_final_ties():
    from zadu.kernels import spearman

    ordered = np.array([0.0, 0.0, 1.0, np.nextafter(1.0, 2), 5.0, 5.0, 5.0])
    expected = rankdata(ordered)
    spearman._replace_with_midranks(ordered)
    np.testing.assert_array_equal(ordered, expected)
    with pytest.raises(ValueError, match="same shape"):
        pair_ranks.order(ordered, paired=expected[:-1])


def test_large_gather_checks_both_index_bounds():
    a = np.arange(524288, dtype=float)
    ids = np.arange(len(a), dtype=np.int32)
    ids[:2] = [-1, -len(a)]
    np.testing.assert_array_equal(pair_ranks.gather(a, ids), a[ids])
    for invalid in (-len(a) - 1, len(a)):
        ids[-1] = invalid
        with pytest.raises(IndexError):
            pair_ranks.gather(a, ids)
