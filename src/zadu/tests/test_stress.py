"""Normalized Stress in matching distance units (Smelser et al., Eq. 2)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import PairStrategy
from zadu.kernels import PairAccumulator
from zadu.measures import stress


def check(x, y, expected):
    target = pytest.approx(expected, abs=0, rel=1e-12)
    assert stress.measure(x, y)["stress"] == target
    for budget in (None, 8192):
        obj = ZADU(
            [make_spec("stress")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
            return_local=True,
        )
        (score,), (local,) = obj.measure(y)
        assert local is None and score["stress"] == target
        detail = obj.last_run_info["resources"][-1]["details"]
        assert detail["pair_count"] == len(x) * (len(x) - 1) // 2
    return detail


@pytest.mark.parametrize("factor", [1.0, 1.0e-300, 1.0e-200, 1.0e150, 1.0e200, 1.0e300])
def test_relative_units_and_collapse(factor):
    x = np.arange(3.0)[:, None] * factor
    y = x.copy()
    y[-1] = 3 * factor
    check(x, y, math.sqrt(1 / 3))
    check(x, 3 * x, 2.0)
    check(x, x, 0.0)
    check(x, x * 0, 1.0)


def test_underflow_and_overflow_boundaries():
    for value in (np.nextafter(0.0, 1.0), np.finfo(float).max):
        x = np.array([-value, 0.0, value])[:, None]
        check(x, x, 0.0)
        check(x, np.zeros_like(x), 1.0)
    a = np.array([[0.0], [1.0]])
    check(a * 1e-300, a, 1e300)
    check(a * 1e300, a, 1.0)
    check(a * 1e154, a * 5e153, 0.5)
    check(np.column_stack((a * 1e-250, np.full(2, 1e300))), a * 2e-250, 1.0)
    for fn in (stress.measure, lambda x, y: ZADU([make_spec("stress")], x).measure(y)):
        with pytest.raises(ValueError, match="undefined"):
            fn(a * 0, a)
        with pytest.raises(ValueError, match="range"):
            fn(a * 1e-300, a * 1e300)


def test_cached_distances_are_authoritative():
    x = np.arange(4.0)[:, None]
    a = cdist(x, x)
    b = a * 0
    assert stress.measure(x, x, (a, b)) == {"stress": 1.0}
    assert stress.measure(x, x, (a * 1e-280, a * 1e-100))["stress"] == pytest.approx(
        1e180
    )
    for bad in (a[:-1], np.triu(a), a + 1, -a, a * np.nan):
        with pytest.raises(ValueError):
            stress.measure(x, x, (a, bad))
    with pytest.raises(ValueError):
        stress.measure(x, x, (a,))
    with pytest.raises(ValueError):
        stress.measure(x, x, (b, a))
    other = b.copy()
    other[0, 1] = other[1, 0] = 1.0
    small = other.copy()
    small[2, 3] = small[3, 2] = 1e-250
    assert stress.measure(x, x, (other, small))["stress"] == pytest.approx(
        1e-250, abs=0, rel=1e-12
    )


def test_duplicate_rows_and_mixed_reuse():
    x = np.arange(100.0)[:, None] // 3
    y = np.cos(x)
    expected = np.linalg.norm(pdist(x) - pdist(y)) / np.linalg.norm(pdist(x))
    assert check(x, y, expected)["block_count"] > 1
    for budget in (None, 8192):
        obj = ZADU(
            [make_spec(k) for k in ("stress", "pr", "sn_stress", "stress")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
        )
        for z in (y, x * 3):
            a, p, s, b = obj.measure(z)
            assert a == b == pytest.approx(stress.measure(x, z), rel=1e-12, abs=1e-12)
            assert p["pearson_r"] == pytest.approx(
                np.corrcoef(pdist(x), pdist(z))[0, 1]
            )
            assert obj.last_run_info["resources"][-1]["consumer_indices"] == [
                0,
                1,
                2,
                3,
            ]
            if z is not y:
                assert s["scale_normalized_stress"] == pytest.approx(0.0, abs=1e-12)


def test_cache_statistics_validation():
    x = np.arange(4.0)[:, None]
    acc = PairAccumulator(needs_pearson=False, needs_scale=False)
    acc.update(pdist(x), pdist(3 * x))
    s = acc.finalize(strategy=PairStrategy.CONDENSED, block_rows=None, chunk_pairs=6)
    assert stress.measure(x, x, pair_statistics=s)["stress"] == pytest.approx(2)
    for bad in (
        replace(s, count=3),
        replace(s, sum_squared_difference=-1.0),
        replace(s, sum_orig_squared=np.inf),
    ):
        with pytest.raises(ValueError):
            stress.measure(x, x, pair_statistics=bad)
    with pytest.raises(ValueError):
        stress.measure(x, x, (cdist(x, x), cdist(x, x)), s)


def test_short_distance_among_long_ones():
    x = np.array([0.0, 1.0e-250, 1.0])[:, None]
    check(x, np.round(x), 1.0e-250 / math.sqrt(2))
    x = np.arange(100.0)[:, None]
    x[-1] = 1e-250
    y = x.copy()
    y[-1] = 0.0
    details = check(x, y, 1e-250 / np.linalg.norm(pdist(y)))
    assert details["block_count"] > 1


def test_repeated_scaled_projections_and_geodesic_units():
    x = np.arange(100.0)[:, None] * 1.0e-250
    for budget in (None, 8192):
        config = ExecutionConfig(memory_budget=budget)
        z = ZADU([make_spec("stress"), make_spec("pr")], x, execution=config)
        for k in (3.0, 0.5, 1.0e250):
            a, p = z.measure(x * k)
            assert a["stress"] == pytest.approx(abs(k - 1.0))
            assert p["pearson_r"] == pytest.approx(1.0)
    geo = np.array([[0.0, 0.0], [np.pi / 2, 0.0]])
    runner = ZADU([make_spec("stress")], geo, geodesic=True)
    assert runner.measure(np.array([[0.0], [1e200]]))[0]["stress"] == pytest.approx(
        1e200 / (np.pi / 2)
    )
