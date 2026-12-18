"""Directed and union ND regression cases, including exact signed reductions."""

import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from zadu import ZADU, make_spec
from zadu.engine.resources import NeighborStatistics
from zadu.kernels import nd as kernel
from zadu.measures import neighbor_dissimilarity as nd
from zadu.measures.utils import knn

X = np.array([[1, 0, 2], [4, 2, 1], [2, 5, 2], [9, 0, 3], [6, 9, 2], [13, 5, 1]])
Y = np.array([[2, 0], [6, 3], [3, 7], [8, 1], [1, 8], [9, 4]])
KEY = "neighbor_dissimilarity"


@pytest.mark.parametrize("mode,want", [("directed", (6, 18)), ("undirected", (8, 20))])
def test_both_signed_sums_and_caches(mode, want):
    ix, iy = (knn.knn(points, 4) for points in (X, Y))
    for block in (1, 2, 4, 6):
        assert kernel.energies(ix[:, :2], iy[:, :2], mode, block_rows=block) == want
        assert (
            kernel.energies(iy[:, :2], ix[:, :2], mode, block_rows=block) == want[::-1]
        )
    expected = {KEY: math.sqrt(max(want)) / 2}
    assert nd.measure(X, Y, 2, graph_mode=mode) == expected
    assert nd.measure(X, Y, 2, None, (ix, iy), graph_mode=mode) == expected
    a, b = (knn.snn(points, 2, directed=mode == "directed") for points in (X, Y))
    assert nd.measure(X, Y, 2, (a, b), graph_mode=mode) == expected
    assert (
        nd.measure(
            X,
            Y,
            2,
            (a.toarray().astype(np.uint32), b.toarray().astype(float)),
            graph_mode=mode,
        )
        == expected
    )
    assert ZADU([make_spec("nd", k=2, graph_mode=mode)], X).measure(Y) == [expected]


def test_default_and_mixed_graph_modes():
    assert nd.measure(X, Y, 2) == {KEY: math.sqrt(18) / 2}
    specs = [
        make_spec("nd", k=2, graph_mode="undirected"),
        make_spec("nd", k=2),
        make_spec("lcmc", k=3),
        make_spec("nd", k=1),
        make_spec("nd", k=2, tie_method="index"),
    ]
    runner = ZADU(specs, X)
    scores = runner.measure(Y)
    assert scores[0] == {KEY: math.sqrt(20) / 2}
    assert scores[1] == scores[4] == nd.measure(X, Y, 2)
    assert scores[3] == nd.measure(X, Y, 1)
    info = runner.last_run_info
    assert info["metrics"][1]["effective_params"] == dict(
        k=2, graph_mode="directed", tie_method="index"
    )
    (r,) = [r for r in info["resources"] if r["kind"] == "neighbor_statistics"]
    assert r["consumer_count"] == 5
    assert r["details"]["nd_requests"] == [
        dict(k=1, graph_mode="directed"),
        dict(k=2, graph_mode="directed"),
        dict(k=2, graph_mode="undirected"),
    ]
    assert sum(r["bytes"] for r in info["resources"]) == runner.estimated_cache_bytes
    assert runner.measure(X)[0] == runner.measure(X)[1] == {KEY: 0.0}


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weighting", ["binary", "rank"])
def test_snn_direction_and_weighting_are_independent(directed, weighting):
    ids = knn.knn(X, 3)
    a = np.zeros((len(X), len(X)), dtype=int)
    for i, row in enumerate(ids):
        for j, t in enumerate(row[:2]):
            a[i, t] = 2 - j if weighting == "rank" else 1
    if not directed:
        a = np.maximum(a, a.T)
    expected = a @ a.T
    np.fill_diagonal(expected, 0)
    actual = knn.snn(X, 2, directed=directed, weighting=weighting, knn_indices=ids)
    np.testing.assert_array_equal(actual.toarray(), expected)
    if directed and weighting == "binary":
        np.testing.assert_array_equal(knn.snn(X, 2).toarray(), expected)


@pytest.mark.parametrize("k", [1, 2, 5])
def test_ties_and_full_width(k):
    x = np.zeros_like(X)
    for mode in ("directed", "undirected"):
        got = nd.measure(x, Y, k, graph_mode=mode)
        assert got == nd.measure(Y, x, k, graph_mode=mode)
        if k == len(x) - 1:
            assert got[KEY] == 0


@pytest.mark.parametrize(
    "param,value,error",
    [
        ("tie_method", "expected", ValueError),
        ("tie_method", None, TypeError),
        ("graph_mode", "union", ValueError),
        ("graph_mode", True, TypeError),
        ("graph_mode", None, TypeError),
        ("graph_mode", "rank", ValueError),
    ],
)
def test_bad_options(param, value, error):
    params = {param: value, "k": 2}
    with pytest.raises(error, match=param):
        nd.measure(X, Y, **params)
    with pytest.raises(error, match=param):
        ZADU([make_spec("nd", **params)], X)


def test_weighting_only_available_on_snn():
    with pytest.raises(TypeError, match="weighting"):
        nd.measure(X, Y, 2, weighting="rank")
    with pytest.raises(ValueError, match="weighting"):
        ZADU([make_spec("nd", k=2, weighting="rank")], X)
    for opt, exc in [
        ({"weighting": "weighted"}, ValueError),
        ({"weighting": True}, TypeError),
        ({"directed": 1}, TypeError),
        ({"tie_method": "stable"}, ValueError),
    ]:
        with pytest.raises(exc):
            knn.snn(X, 2, **opt)


def test_reject_incompatible_statistics():
    legacy = NeighborStatistics({}, {2: math.sqrt(20) / 2})
    with pytest.raises(ValueError, match="graph_mode"):
        nd.measure(X, Y, 2, neighbor_statistics=legacy)
    assert nd.measure(
        X, Y, 2, neighbor_statistics=legacy, graph_mode="undirected"
    ) == nd.measure(X, Y, 2, graph_mode="undirected")
    a = knn.snn(X, 2)
    with pytest.raises(ValueError, match="only one"):
        nd.measure(X, Y, 2, (a, a), (X, Y))
    for bad in [
        np.eye(6),
        np.zeros((4, 4)),
        a.toarray() + 0.5,
        np.full((6, 6), np.nan),
        np.triu(a.toarray()),
        knn.snn(X, 2, weighting="rank"),
    ]:
        with pytest.raises(ValueError):
            nd.measure(X, Y, 2, (a, bad))


def test_integer_reduction_does_not_wrap():
    large = 2**31 - 1
    a = np.array([large] * 4, dtype=np.int32)
    assert kernel._squares(a) == 4 * large**2
    delta = csr_matrix(
        np.array([[0, large, -large], [large, 0, -large]], dtype=np.int32)
    )
    assert kernel.signed_sums(delta) == (2 * large**2, 2 * large**2)
    # Reject an unsafe weighted product before allocating a large graph.
    huge = np.broadcast_to(np.array(0), (4000001, 4000000))
    with pytest.raises(OverflowError):
        kernel.adjacency(huge, directed=True, weighting="rank")


def test_union_can_hide_a_change_even_without_ties():
    x = np.array([0, 1, 3, 7])[:, None]
    y = np.array([1, 0, 7, 3])[:, None]
    assert nd.measure(x, y, 1)[KEY] == math.sqrt(2)
    assert nd.measure(x, y, 1, graph_mode="undirected")[KEY] == 0


def test_cutoff_tie_changes_directed_membership():
    x = np.array([0, 1, 3, 7])[:, None]
    y = np.array([0, 1, -1, 3])[:, None]
    order = [0, 2, 1, 3]
    assert nd.measure(x, y, 1)[KEY] == 2
    assert nd.measure(x[order], y[order], 1)[KEY] == math.sqrt(2)
