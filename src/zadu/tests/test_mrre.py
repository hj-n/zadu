"""Regression cases for directional rank weights and the two MRRE divisors."""

from fractions import Fraction

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.engine.resources import RankComparisons
from zadu.measures import mean_relative_rank_error as mrre
from zadu.measures.utils import knn


@pytest.mark.parametrize("policy", ["theoretical", "paper"])
def test_only_neighbor(policy):
    x = np.array([[0], [1]])
    y = np.zeros_like(x)
    params = dict(k=1, normalization=policy)
    g, local = mrre.measure(x, y, return_local=True, **params)
    assert g == {"mrre_false": 1.0, "mrre_missing": 1.0}
    assert [g] == ZADU([make_spec("mrre", **params)], x).measure(y)
    for scores in local.values():
        np.testing.assert_array_equal(scores, np.ones(2))


def test_cut_and_published_divisors():
    assert Fraction(*mrre._divisor(30, 20, "theoretical")) == Fraction(
        242591407, 3233230
    )
    assert Fraction(*mrre._divisor(30, 20, "paper")) == Fraction(17273270389, 232792560)


def test_weights_at_full_width():
    x = np.arange(5)[:, None]
    # The maximizing assignment at the first anchor is (4,3,1,2).
    divisor = 3 + 1 / 2 + 2 / 3 + 2 / 4
    for order, loss in [([0, 2, 1, 3, 4], 1 + 1 / 2), ([0, 1, 2, 4, 3], 1 / 3 + 1 / 4)]:
        _, local = mrre.measure(x, x[order], k=4, return_local=True)
        for scores in local.values():
            assert scores[0] == pytest.approx(1 - loss / divisor, abs=1e-15)


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("tie_method", "expected", ValueError),
        ("tie_method", "stable", ValueError),
        ("tie_method", None, TypeError),
        ("normalization", "optimal", ValueError),
        ("normalization", "Paper", ValueError),
        ("normalization", True, TypeError),
    ],
)
def test_bad_options(key, value, error):
    x = np.arange(6)[:, None]
    p = {key: value, "k": 2}
    with pytest.raises(error, match=key):
        mrre.measure(x, x, **p)
    with pytest.raises(error, match=key):
        ZADU([make_spec("mrre", **p)], x)


@pytest.mark.parametrize("policy", ["theoretical", "paper"])
def test_cached_prefix_and_direction(policy):
    x = np.arange(6)[:, None]
    y = x[[2, 1, 3, 5, 0, 4]]
    ix, rx = knn.knn_with_ranking(x, 4)
    iy, ry = knn.knn_with_ranking(y, 4)
    cache = tuple(a.astype(np.uint32) for a in (ix, rx, iy, ry))
    g, pointwise = mrre.measure(x, y, 2, cache, True, normalization=policy)
    assert g == mrre.measure(x, y, 2, normalization=policy)
    assert g["mrre_false"] != g["mrre_missing"]
    assert (
        g["mrre_false"] == mrre.measure(y, x, 2, normalization=policy)["mrre_missing"]
    )
    value, local = mrre.mrre_computation(rx, ry, iy, 2, True, normalization=policy)
    assert value == g["mrre_false"]
    np.testing.assert_array_equal(local, pointwise["local_mrre_false"])
    with pytest.raises(ValueError, match="disagree"):
        mrre.mrre_computation(rx, ry, iy[:, ::-1], 2)
    small = RankComparisons(rx[:, :1], ry[:, :1], ix, iy, {}, {})
    with pytest.raises(ValueError, match="at least k"):
        mrre.measure(x, y, 2, rank_comparisons=small)
    with pytest.raises(ValueError, match="only one"):
        mrre.measure(x, y, 2, cache, rank_comparisons=small)


def test_shared_ranks_across_modes_and_measures():
    x = np.arange(6)[:, None]
    specs = [
        make_spec("tnc", k=1, tie_method="index"),
        make_spec("mrre", k=2),
        make_spec("ca_tnc", k=3, tie_method="index"),
        make_spec("mrre", k=4, normalization="paper"),
    ]
    runner = ZADU(specs, x, return_local=True)
    for y, labels in [
        (x[[2, 1, 3, 5, 0, 4]], np.arange(6) % 2),
        (np.zeros_like(x), np.arange(6) % 3),
    ]:
        gs, ls = runner.measure(y, label=labels)
        for i, k, p in [(1, 2, "theoretical"), (3, 4, "paper")]:
            g, pointwise = mrre.measure(x, y, k=k, normalization=p, return_local=True)
            assert gs[i] == g
            for key in pointwise:
                np.testing.assert_array_equal(ls[i][key], pointwise[key])
        (resource,) = [
            r
            for r in runner.last_run_info["resources"]
            if r["kind"] == "rank_comparisons"
        ]
        assert resource["consumer_count"] == 4
        assert resource["details"]["requested_ks"] == [1, 2, 3, 4]
        assert resource["details"]["membership_ks"] == []
