"""Integration boundaries for index-ordered, chance-corrected overlap."""

from fractions import Fraction

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.engine.resources import NeighborStatistics
from zadu.measures import local_continuity_meta_criteria as lcmc
from zadu.measures.utils import knn


def both(x, y, k):
    scores, local = lcmc.measure(x, y, k=k, return_local=True)
    spec = make_spec("lcmc", k=k, tie_method="index")
    (scheduled,), (rows,) = ZADU([spec], x, return_local=True).measure(y)
    assert scheduled == scores
    np.testing.assert_array_equal(rows["local_lcmc"], local["local_lcmc"])
    return scores["lcmc"], local["local_lcmc"]


@pytest.mark.parametrize(
    "method,error",
    [
        ("expected", ValueError),
        ("stable", ValueError),
        ("Index", ValueError),
        (None, TypeError),
        (False, TypeError),
    ],
)
def test_invalid_tie_method(method, error):
    x = np.arange(6)[:, None]
    with pytest.raises(error, match="tie_method"):
        lcmc.measure(x, x, k=1, tie_method=method)
    with pytest.raises(error, match="tie_method"):
        ZADU([make_spec("lcmc", k=1, tie_method=method)], x)


def test_cutoff_order_and_negative_scores():
    x, y = np.array([[0, 1, 4], [0, 1, -1]])[:, :, None]
    assert both(x, y, 1)[0] == 1 / 6
    order = [0, 2, 1]
    assert both(x[order], y[order], 1)[0] == -1 / 6


def test_near_tie_uses_stored_coordinates():
    # The first two squared distances round to one in binary64.
    x = np.array([[0, 0], [1, 2.0**-28], [1, 0], [2, 1], [3, 1]])
    y = np.array([0, 3, 1, 4, 7])[:, None]
    score, local = both(x, y, 1)
    np.testing.assert_array_equal(local, [0.75, -0.25, -0.25, -0.25, 0.75])
    assert score == 3 / 20
    swapped, reverse = both(y, x, 1)
    assert swapped == score
    np.testing.assert_array_equal(reverse, local)


@pytest.mark.parametrize("n,k", [(2, 1), (6, 2), (6, 5), (100, 70), (100, 99)])
def test_duplicates_and_maximum(n, k):
    x = np.zeros((n, 1))
    score, local = both(x, x.copy(), k)
    assert score == float(1 - Fraction(k, n - 1))
    np.testing.assert_array_equal(local, np.full(n, score))


def test_cached_prefix_uses_membership_and_exact_global_cancellation():
    x = np.arange(10)[:, None]
    ids = (np.arange(10)[:, None] + np.arange(1, 6)) % 10
    other = ids.copy()
    # Two shared IDs on the first five rows, none on the remaining five.
    other[:5, :3] = ids[:5, [1, 0, 3]]
    other[:5, 3] = ids[:5, 2]
    other[5:] = (ids[5:] + 3) % 10
    cache = (ids.astype(np.uint32), other.astype(np.uint32))
    g, local = lcmc.measure(x, x, 3, cache, True)
    assert g == {"lcmc": 0.0}
    np.testing.assert_array_equal(local["local_lcmc"], [1 / 3] * 5 + [-1 / 3] * 5)
    assert lcmc.measure(x, x, 3, (cache[0][:, :3][:, ::-1], cache[1])) == g


def test_cache_checks_and_previous_local_only_statistics():
    x = np.arange(6)[:, None]
    ids = knn.knn(x, 2)
    stats = NeighborStatistics({2: np.full(6, 0.6)}, {})
    assert lcmc.measure(x, x, 2, neighbor_statistics=stats) == {"lcmc": 0.6}
    with pytest.raises(ValueError, match="requested k"):
        lcmc.measure(x, x, 1, neighbor_statistics=stats)
    with pytest.raises(ValueError, match="only one"):
        lcmc.measure(x, x, 2, (ids, ids), neighbor_statistics=stats)
    with pytest.raises(ValueError, match="ID tables"):
        lcmc.measure(x, x, 2, (ids,))
    with pytest.raises(ValueError, match="duplicate"):
        lcmc.measure(x, x, 2, (ids, ids[:, [0, 0]]))


def test_mix_and_reuse_across_projections():
    x = np.arange(12)[:, None]
    runner = ZADU(
        [
            make_spec("lcmc", k=3),
            make_spec("nd", k=2),
            make_spec("lcmc", k=1),
            make_spec("lcmc", k=3, tie_method="index"),
        ],
        x,
        return_local=True,
    )
    for y in (x, np.zeros_like(x)):
        scores, local = runner.measure(y)
        info = runner.last_run_info
        for i, k in ((0, 3), (2, 1), (3, 3)):
            assert info["metrics"][i]["effective_params"] == {
                "k": k,
                "tie_method": "index",
            }
            g, rows = lcmc.measure(x, y, k=k, return_local=True)
            assert scores[i] == g
            np.testing.assert_array_equal(local[i]["local_lcmc"], rows["local_lcmc"])
        (stats,) = [r for r in info["resources"] if r["kind"] == "neighbor_statistics"]
        assert stats["consumer_count"] == 4
        assert stats["details"]["lcmc_ks"] == [1, 3]
        assert stats["details"]["neighbor_dissimilarity_ks"] == [2]
        assert (
            sum(r["bytes"] for r in info["resources"]) == runner.estimated_cache_bytes
        )
