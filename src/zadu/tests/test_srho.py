"""Average ranks over all unordered pairs, with exact integer products."""

from itertools import permutations

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import OrderedPairStatistics, PairStrategy
from zadu.kernels import spearman
from zadu.measures import spearman_rho as srho


def runner(x, external, specs=("srho",)):
    config = (
        ExecutionConfig(
            pair_order_strategy="external", memory_budget=8192, temporary_budget="8MiB"
        )
        if external
        else ExecutionConfig()
    )
    return ZADU([make_spec(key) for key in specs], x, execution=config)


def check(x, y, r):
    expected = pytest.approx(r, abs=1e-12, rel=0)
    assert srho.measure(x, y)["spearman_rho"] == expected
    for ext in (False, True):
        z = runner(x, ext)
        assert z.measure(y)[0]["spearman_rho"] == expected
        detail = z.last_run_info["resources"][-1]["details"]
        assert detail["pair_count"] == len(x) * (len(x) - 1) // 2
    return detail


def test_average_ties_are_invariant_to_joint_row_permutation():
    x = np.arange(3.0)[:, None]
    y = x[[0, 2, 1]]
    for order in permutations(range(3)):
        check(x[list(order)], y[list(order)], -0.5)
    check(x**2, x**3, 1.0)


def test_ties_across_runs_and_duplicate_rows():
    x = np.repeat(np.arange(4.0), 16)[:, None]
    y = np.roll(x, 10, axis=0)
    detail = check(x, y, spearmanr(pdist(x), pdist(y)).statistic)
    assert detail["initial_original_run_count"] > 1 and detail["workspace_removed"]
    check(x[::-1], y[::-1], spearmanr(pdist(x), pdist(y)).statistic)


@pytest.mark.parametrize("scale", [1e-300, 1e-190, 1e200, 1e300])
def test_extreme_units(scale):
    x = np.array([0.0, 0.0, 1.0, 3.0, 7.0, 15.0])[:, None]
    y = x[[2, 1, 3, 4, 0, 5]]
    r = spearmanr(pdist(x), pdist(y)).statistic
    check(x * scale, y, r)
    check(x, y * scale, r)


def test_computed_distance_ties_and_constants():
    x = np.arange(5.0)[:, None]
    y = np.eye(5)
    y[0, 0] += 2.0**-52
    for bad in (y, np.eye(5), x * 0):
        with pytest.raises(ValueError, match="constant"):
            srho.measure(x, bad)
        for ext in (False, True):
            with pytest.raises(ValueError, match="constant"):
                runner(bad, ext).measure(x)
    with pytest.raises(ValueError, match="3"):
        srho.measure(x[:2], x[:2])
    with pytest.raises(ValueError, match="3"):
        runner(x[:2], False)


def test_cached_distances_and_statistics():
    x = np.arange(5.0)[:, None]
    a = cdist(x, x)
    b = a.copy()
    b[0, 1] = b[1, 0] = np.nextafter(1.0, 2.0)
    upper = np.triu_indices(5, 1)
    r = spearmanr(a[upper], b[upper]).statistic
    assert r < 1
    assert srho.measure(x, x, (a, b))["spearman_rho"] == pytest.approx(r)
    for bad in [a[:-1], -a, np.triu(a), a + 1, a * np.nan]:
        with pytest.raises(ValueError):
            srho.measure(x, x, (a, bad))
    for value, count in [(np.nan, 10), (1.01, 10), (0.0, 5)]:
        s = OrderedPairStatistics(
            spearman_rho=value,
            non_metric_stress=None,
            strategy=PairStrategy.CONDENSED,
            pair_count=count,
        )
        with pytest.raises(ValueError):
            srho.measure(x, x, ordered_pair_statistics=s)


def test_integer_blocks_can_exceed_int64_in_total():
    from zadu.kernels.external_order import _rank_products

    # More than 2**63 in the sum of squares. Reversing the ranks gives -1.
    m = 3_100_000
    ranks = np.arange(1, m + 1, dtype=float)
    indices = np.arange(m - 1, -1, -1, dtype=np.int32)
    total = m * (m * m - 1) // 3
    assert total > 2**63
    assert spearman.correlation(ranks, ranks[::-1]) == pytest.approx(-1)
    chunks = list(_rank_products(ranks, indices, ranks, spearman.block_size(m)))
    assert tuple(map(sum, zip(*chunks, strict=True))) == (total, total, -total)
    for n in [m, 10**8, 3_000_000_000]:
        assert 0 < spearman.block_size(n) * (n - 1) ** 2 < 2**63
    assert spearman.block_size(4_000_000_000) == 0


@pytest.mark.parametrize("external", [False, True])
def test_reuse_with_isotonic_regression(external):
    x = np.arange(40.0)[:, None]
    obj = runner(x, external, ("srho", "nm_stress", "srho"))
    for y in (x**2, x[(np.arange(40) * 13) % 40]):
        a, b, c = obj.measure(y)
        assert a == c and a["spearman_rho"] == pytest.approx(
            spearmanr(pdist(x), pdist(y)).statistic, abs=1e-12
        )
        assert b == runner(x, external, ("nm_stress",)).measure(y)[0]
        assert obj.last_run_info["resources"][-1]["consumer_indices"] == [0, 1, 2]


def test_identical_and_reversed_ranks_at_rounding_boundary():
    m = 2258 * 2257 // 2
    energy = m * (m * m - 1) // 3
    for sign in (-1, 1):
        assert spearman.from_products([(energy, energy, sign * energy)]) == sign


def test_tie_spans_accumulator_blocks_and_python_fallback(monkeypatch):
    x = np.arange(40.0)[:, None]
    y = np.repeat(np.arange(4.0), 10)[:, None]
    expected = spearmanr(pdist(x), pdist(y)).statistic
    for size in (3, 0):
        monkeypatch.setattr(spearman, "block_size", lambda count, size=size: size)
        check(x, y, expected)


def test_same_geodesic_ties_across_strategies():
    x = np.array([[0, 0], [1, 0.5], [-1, 0.5], [1, -0.5], [-1, -0.5], [0, 0.5]])
    y = np.arange(6.0)[:, None]
    configs = (
        ExecutionConfig(),
        ExecutionConfig(
            pair_order_strategy="external", memory_budget=8192, temporary_budget="2MiB"
        ),
    )
    scores = [
        ZADU([make_spec("srho")], x, geodesic=True, execution=c).measure(y)
        for c in configs
    ]
    assert scores[0] == scores[1]


def test_self_pairs_would_reverse_the_sign():
    x = np.array([0.0, 1.0, 3.0])[:, None]
    y = x[[0, 2, 1]]
    check(x, y, -1.0)
    assert spearmanr(cdist(x, x).ravel(), cdist(y, y).ravel()).statistic > 0


def test_computed_ties_differ_from_exact_coordinate_order():
    # 1 and sqrt(1 + 2**-56) both round to 1 in the distance calculation.
    x = np.arange(3.0)[:, None]
    y = np.array([[0.0, 0.0], [1.0, 2.0**-28], [1.0, 0.0]])
    assert pdist(y)[0] == pdist(y)[1]
    check(x, y, 0.5)
