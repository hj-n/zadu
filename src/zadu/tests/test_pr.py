"""Signed distances on i<j, including repeated lengths (Heiser & Lau, 2020)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import PairStrategy
from zadu.kernels import PairAccumulator, pearson_from_statistics
from zadu.measures import pearson_r as pr


def check(x, y, expected):
    result = pr.measure(x, y)
    assert result == pytest.approx(dict(pearson_r=expected), abs=1e-12, rel=0)
    for budget in (None, 8192):
        runner = ZADU(
            [make_spec("pr")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
            return_local=True,
        )
        (score,), (local,) = runner.measure(y)
        assert local is None and score == pytest.approx(result, abs=1e-12, rel=0)
        details = runner.last_run_info["resources"][-1]["details"]
        assert details["pair_count"] == len(x) * (len(x) - 1) // 2
    return details


def test_sign_pair_order_and_affine_relation():
    x = np.array([0.0, 1.0, 3.0])[:, None]
    y = x[[0, 2, 1]]
    check(x, y, -1.0)
    assert np.corrcoef(cdist(x, x).ravel(), cdist(y, y).ravel())[0, 1] == pytest.approx(
        1 / 3
    )
    check(np.array([[0, 0], [3, 0], [3, 4]]), x, 1.0)
    check(
        x,
        np.array([[0.0], [1.0], [101.0]]),
        np.corrcoef([1, 3, 2], [1, 101, 100])[0, 1],
    )


@pytest.mark.parametrize("factor", [1.0e-300, 1.0e-190, 1.0e151, 1.0e250, 1.0e305])
def test_extreme_units_and_block_merges(factor):
    x = np.arange(100.0)[:, None]
    y = x * factor
    for a, b in [(x, y), (y, x), (y, y)]:
        details = check(a, b, 1.0)
        assert details["block_count"] > 1
    z = x.copy()
    z[::4] *= -1
    check(y, z, np.corrcoef(pdist(x), pdist(z))[0, 1])


def test_exceed_float64_diameter_and_subnormal_length():
    for scale in (np.finfo(float).max, np.nextafter(0.0, 1.0)):
        x = np.array([-scale, 0.0, scale])[:, None]
        check(x, x[[0, 2, 1]], -0.5)


@pytest.mark.parametrize("power", [10, 38, 48, 52])
def test_almost_regular_simplex(power):
    x = np.eye(5)
    x[0, 0] += 2.0**-power
    y = x[[1, 0, 2, 3, 4]]
    # Each vector has four long pairs. Just one is long in both spaces.
    info = check(x, y, -0.25)
    assert info["pearson_refined"]
    check(x, y * 8, -0.25)
    if power == 52:
        # Distances already rounded to a constant are authoritative if supplied.
        with pytest.raises(ValueError, match="constant"):
            pr.measure(x, y, (cdist(x, x), cdist(y, y)))


def test_tiny_orthogonal_perturbation_and_exact_zero_variance():
    x = np.column_stack([np.eye(5), np.zeros(5)])
    x[0, -1] = 1e-200
    check(x, x[[1, 0, 2, 3, 4]], -0.25)
    for bad in (np.eye(5), np.zeros((5, 1))):
        for a, b in [(bad, x), (x, bad)]:
            with pytest.raises(ValueError, match="constant"):
                pr.measure(a, b)
            with pytest.raises(ValueError, match="constant"):
                ZADU([make_spec("pr")], a).measure(b)
    with pytest.raises(ValueError, match="3"):
        pr.measure(x[:2], x[:2])
    with pytest.raises(ValueError, match="3"):
        ZADU([make_spec("pr")], x[:2])


def test_direct_cache_validation_and_duplicate_rows():
    x = np.array([[0.0], [0.0], [1.0], [3.0]])
    y = np.array([[0.0], [2.0], [1.0], [2.0]])
    a, b = cdist(x, x), cdist(y, y)
    r = np.corrcoef(pdist(x), pdist(y))[0, 1]
    check(x, y, r)
    assert pr.measure(x, y, (a, b))["pearson_r"] == pytest.approx(r)
    for bad in (a[:-1], -a, np.triu(a), a + 1, a * np.nan):
        with pytest.raises(ValueError):
            pr.measure(x, y, (bad, b))
    with pytest.raises(ValueError):
        pr.measure(x, y, (a,))
    narrow = np.full((4, 4), 1.0)
    np.fill_diagonal(narrow, 0.0)
    narrow[0, 1] = narrow[1, 0] = np.nextafter(1.0, 2.0)
    assert pr.measure(x, y, (narrow, narrow))["pearson_r"] == pytest.approx(1.0)


def test_accumulator_keeps_stress_units_and_detects_invalid_statistics():
    a = PairAccumulator()
    x = np.array([0.0, 1.0, 3.0, 100.0, 1e8])
    y = np.array([3.0, 1.0, 0.0, 6.0, 4.0])
    for i in range(len(x)):
        a.update(x[i : i + 1], y[i : i + 1])
    s = a.finalize(strategy=PairStrategy.STREAMING, block_rows=1, chunk_pairs=None)
    assert pearson_from_statistics(s) == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert s.sum_orig_squared == pytest.approx(x @ x)
    assert s.sum_squared_difference == pytest.approx((x - y) @ (x - y))
    for corrupt in [
        replace(s, co_moment=np.nan),
        replace(s, m2_emb=math.inf),
        replace(s, co_moment=1000.0),
    ]:
        with pytest.raises(ValueError):
            pearson_from_statistics(corrupt)


def test_reuse_with_stress_and_across_projections():
    x = np.arange(100.0)[:, None]
    y = np.cos(x)
    specs = [make_spec(k) for k in ("stress", "pr", "sn_stress", "pr")]
    for budget in (8192, None):
        obj = ZADU(specs, x, execution=ExecutionConfig(memory_budget=budget))
        for z in (y, y * 100, x * 8):
            scores = obj.measure(z)
            resource = obj.last_run_info["resources"][-1]
            assert resource["consumer_indices"] == [0, 1, 2, 3]
            assert scores[1] == scores[3]
            assert scores[1]["pearson_r"] == pytest.approx(
                np.corrcoef(pdist(x), pdist(z))[0, 1], abs=1e-12
            )
            assert scores[0]["stress"] == pytest.approx(
                np.linalg.norm(pdist(x) - pdist(z)) / np.linalg.norm(pdist(x))
            )


def test_refinement_preserves_geodesic_original():
    from zadu.backends.numpy_backend import NumpyResourceProvider

    x = np.array([[0, 0], [1, 0.8], [-1, 0.2], [2, -0.5], [0, -0.2]])
    y = np.eye(5)
    y[0, 0] += 2.0**-52
    u = NumpyResourceProvider.condensed_distances(x, geodesic=True)
    long_pairs = np.arange(len(u)) < 4
    expected = np.corrcoef(u, long_pairs)[0, 1]
    runner = ZADU([make_spec("pr")], x, geodesic=True)
    assert runner.measure(y)[0]["pearson_r"] == pytest.approx(expected, abs=1e-12)
