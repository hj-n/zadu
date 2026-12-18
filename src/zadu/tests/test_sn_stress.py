"""One positive fitted scale for all pairs (Smelser et al., Eq. 4)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import PairStrategy
from zadu.kernels import PairAccumulator
from zadu.measures import scale_normalized_stress as sn


def check(x, y, expected, *, abs_tol=1e-14):
    target = pytest.approx(expected, abs=abs_tol, rel=1e-12)
    assert sn.measure(x, y) == {"scale_normalized_stress": target}
    for budget in (None, 8192):
        obj = ZADU(
            [make_spec("sn_stress")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
            return_local=True,
        )
        (score,), (local,) = obj.measure(y)
        assert local is None and score["scale_normalized_stress"] == target
        detail = obj.last_run_info["resources"][-1]["details"]
        assert detail["pair_count"] == len(x) * (len(x) - 1) // 2
        assert detail["reduction_passes"] == 2
    return detail


@pytest.mark.parametrize(
    "a,b",
    [
        (1.0, 1.0),
        (1.0, 1e-155),
        (1e-300, 1e300),
        (1e300, 1e-300),
        (1e151, 1e151),
        (2.0**380, 2.0**-380),
    ],
)
def test_extreme_relative_scale(a, b):
    x = np.arange(3.0)[:, None]
    y = np.array([0.0, 1.0, 3.0])[:, None]
    check(x * a, y * b, 1 / math.sqrt(28))
    check(x * a, x * b, 0.0)


def test_tiny_positive_residual_and_exact_scaling():
    x = np.arange(3.0)[:, None]
    check(x, x * 2, 0.0, abs_tol=0.0)
    y = x.copy()
    y[2] += 2.0**-26
    # Squared sine from the cross product of the two three-pair vectors.
    d = 2.0**-26
    check(x, y, d / math.sqrt(12 + 12 * d + 4 * d * d), abs_tol=1e-16)
    u = np.array([0.0, 1e-250, 1.0])[:, None]
    check(u, np.round(u), 1e-250 / math.sqrt(2), abs_tol=0.0)


def test_disjoint_or_collapsed_distances_and_supplied_cache():
    x = np.arange(4.0)[:, None]
    y = x.copy()
    a = cdist(x, x)
    b = a * 0
    for u, v in [(x, x * 0), (x * 0, x)]:
        with pytest.raises(ValueError, match="undefined"):
            sn.measure(u, v)
        with pytest.raises(ValueError, match="undefined"):
            ZADU([make_spec("sn_stress")], u).measure(v)
    for bad in (b, a[:-1], np.triu(a), a + 1, -a, a * np.nan):
        with pytest.raises(ValueError):
            sn.measure(x, y, (a, bad))
    with pytest.raises(ValueError):
        sn.measure(x, y, (a,))
    c = b.copy()
    b[0, 1] = b[1, 0] = 1.0
    c[0, 2] = c[2, 0] = 2.0
    with pytest.raises(ValueError, match="positive"):
        sn.measure(x, y, (b, c))
    c[0, 1] = c[1, 0] = 1.0
    assert sn.measure(x, y, (b * 1e-300, c * 1e300))[
        "scale_normalized_stress"
    ] == pytest.approx(2 / math.sqrt(5))
    c[0, 1] = c[1, 0] = 1e-300
    c[0, 2] = c[2, 0] = 1e300
    assert sn.measure(x, y, (b, c))["scale_normalized_stress"] == 1.0


def test_shared_pair_statistics_and_arbitrary_projection_units():
    x = (np.arange(100.0) // 3)[:, None]
    y = np.cos(x)
    a = pdist(x)
    b = pdist(y)
    expected = np.linalg.norm(a - b * ((a @ b) / (b @ b))) / np.linalg.norm(a)
    assert check(x, y, expected)["block_count"] > 1
    for budget in (None, 8192):
        obj = ZADU(
            [make_spec(k) for k in ("sn_stress", "stress", "pr", "sn_stress")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
        )
        for factor in (1.0, 1.0e-200, 1.0e200):
            fit, raw, pr, copy = obj.measure(y * factor)
            assert fit == copy and fit["scale_normalized_stress"] == pytest.approx(
                expected, abs=1e-12, rel=0
            )
            assert raw["stress"] == pytest.approx(
                math.dist(a, b * factor) / math.hypot(*a), rel=1e-12
            )
            assert pr["pearson_r"] == pytest.approx(np.corrcoef(a, b)[0, 1])
            assert obj.last_run_info["resources"][-1]["consumer_indices"] == [
                0,
                1,
                2,
                3,
            ]


def test_statistics_validation():
    x = np.arange(3.0)[:, None]
    y = np.array([0.0, 1.0, 3.0])[:, None]
    acc = PairAccumulator(needs_pearson=False, needs_stress=False)
    acc.update(pdist(x), pdist(y))
    s = acc.finalize(strategy=PairStrategy.CONDENSED, block_rows=None, chunk_pairs=3)
    assert sn.measure(x, y, pair_statistics=s)[
        "scale_normalized_stress"
    ] == pytest.approx(1 / math.sqrt(28))
    for bad in (
        replace(s, count=1),
        replace(s, sum_product=0),
        replace(s, sum_product=np.inf),
        replace(s, sum_product=20),
        replace(s, scale_residual_squared=-1),
    ):
        with pytest.raises(ValueError):
            sn.measure(x, y, pair_statistics=bad)
    with pytest.raises(ValueError):
        sn.measure(x, y, (cdist(x, x), cdist(y, y)), s)


def test_sharp_maximum_across_distance_blocks():
    # The only pair of unit length in both spaces is (0, 1).
    n = 3000
    x = np.zeros((n, 1))
    y = np.zeros_like(x)
    x[0] = y[1] = 1.0
    target = pytest.approx(math.sqrt(1 - 1 / (n - 1) ** 2), abs=2e-15, rel=0)
    for budget in (None, 8 << 20):
        obj = ZADU(
            [make_spec("sn_stress")],
            x,
            execution=ExecutionConfig(memory_budget=budget),
        )
        assert obj.measure(y)[0]["scale_normalized_stress"] == target
