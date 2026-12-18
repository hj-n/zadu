"""Goldberg and Ritov (2009), equation (4), with matched row identities."""

from fractions import Fraction

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.measures import procrustes as proc
from zadu.measures.utils import knn

X = np.array([0.0, 1.0, 3.0, 4.0])[:, None]
Y = np.array([4.0, 1.0, 3.0, 0.0])[:, None]


def both(x, y, k, target):
    direct = proc.measure(x, y, k)
    runner = ZADU([make_spec("proc", k=k, tie_method="index")], x)
    assert runner.measure(y) == [direct]
    assert direct == pytest.approx({"procrustes": target}, abs=1e-12, rel=0)
    assert [(r["space"], r["k"]) for r in runner.last_run_info["resources"]] == [
        ("orig", k)
    ]


def test_reordering_even_a_full_neighborhood_changes_the_fit():
    # For two rows the local score is the squared relative length change.
    # For three rows minimize over the two possible signs after centering.
    both(X, Y, 2, 2 / 9)
    both(X, Y, 3, 92 / 91)
    both(X, np.array([0, 5, 3, 2])[:, None], 2, 0)


def test_cached_original_prefix_and_legacy_pair():
    ids = knn.knn(X, 3)
    for cache in [ids, (ids, knn.knn(Y, 2))]:
        assert proc.measure(X, Y, 2, cache)["procrustes"] == pytest.approx(2 / 9)
    for bad in [
        ids[:, ::-1],
        ids[:, :1],
        (ids,),
        ids.astype(float),
        np.zeros_like(ids),
    ]:
        with pytest.raises((TypeError, ValueError)):
            proc.measure(X, Y, 2, bad)


def test_cutoff_tie_and_mixed_plan():
    x = np.array([0, 1, -1, 2, -2])[:, None]
    y = np.array([2, 4, 0, 9, -7])[:, None]
    ids = knn.knn(x, 3)
    assert ids[0].tolist() == [1, 2, 3]
    bad = ids.copy()
    bad[0, -1] = 4
    with pytest.raises(ValueError, match="index order"):
        proc.measure(x, y, 3, bad)
    runner = ZADU(
        [make_spec("proc", k=3), make_spec("lcmc", k=2), make_spec("proc", k=2)], x
    )
    for z in [y, x]:
        scores = runner.measure(z)
        assert scores[0] == proc.measure(x, z, 3)
        assert scores[2] == proc.measure(x, z, 2)
        assert [
            (r["space"], r["k"], r["consumer_indices"])
            for r in runner.last_run_info["resources"]
            if r["kind"] == "knn"
        ] == [("orig", 3, [0, 1, 2]), ("emb", 2, [1])]


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_centering_reflection_and_scale(scale):
    x = np.array([[0, 0], [1, 1], [0, 2], [4, 2], [1, 4]], float) * scale
    y = x[:, ::-1]
    both(x, y, 3, 0)
    both(x, y * 2, 3, 1)
    both(x, np.zeros_like(y), 3, 1)
    # All nonzero coordinates are binary multiples of the base. Recover
    # the scale actually represented after multiplying that base by 100.
    ratio = Fraction(100 * scale) / Fraction(scale)
    both(x, y * 100, 3, float((ratio - 1) ** 2))


def test_preserve_small_differences():
    both(X + 2**52, X, 3, 0)
    both(X.astype(np.int64) + 2**62, Y, 2, 2 / 9)
    both(X.astype(np.uint64) + 2**63, Y, 2, 2 / 9)
    x = np.array([-1e308, 1e308, 0.0, 1.0])[:, None]
    both(x, x, 3, 0)


@pytest.mark.parametrize(
    "params,error",
    [
        ({"k": 1}, ValueError),
        ({"k": 4}, ValueError),
        ({"k": True}, TypeError),
        ({"k": 2, "tie_method": "stable"}, ValueError),
        ({"k": 2, "tie_method": None}, TypeError),
    ],
)
def test_bad_options(params, error):
    with pytest.raises(error):
        proc.measure(X, Y, **params)
    with pytest.raises(error):
        ZADU([make_spec("proc", **params)], X)


@pytest.mark.parametrize(
    "x,y,error",
    [
        (np.array([0.1, 0.1, 0.1, 1])[:, None], Y, ValueError),
        (X, np.column_stack((X, Y)), ValueError),
        (X * 1e-200, Y * 1e200, OverflowError),
    ],
)
def test_undefined_patches_dimension_and_overflow(x, y, error):
    with pytest.raises(error):
        proc.measure(x, y, k=2)
    with pytest.raises(error):
        ZADU([make_spec("proc", k=2)], x).measure(y)
