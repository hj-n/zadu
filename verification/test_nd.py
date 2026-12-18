"""ND bounds, replication and the zero-score counterexample."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu.measures import neighbor_dissimilarity

from .checks import DATA, execute
from .lean_nd import (
    CASES,
    EVIDENCE,
    FORMAL,
    exact_case,
    exact_targets,
    graph,
    recorded_targets,
    score_error,
    upper_squared,
)
from .nd_maxima import edge_order, maximum


@pytest.mark.parametrize("mode", ["directed", "undirected"])
def test_nd_changed_pairs(mode):
    data = DATA["nd_pairs"]
    x, y = data["original"], data["projection"]
    assert x == [[0], [1], [7], [9]]
    assert y == [[0], [7], [1], [9]]
    for points in (x, y):
        for (u,) in points:
            assert len({abs(u - v) for (v,) in points}) == 4
    a, b = graph(x, 1, mode), graph(y, 1, mode)
    assert a == [{1}, {0}, {3}, {2}]
    assert b == [{2}, {3}, {0}, {1}]
    assert all(s.isdisjoint(t) for s, t in zip(a, b, strict=True))
    for g in (a, b):
        assert all(not g[i] & g[j] for i in range(4) for j in range(i))
    assert recorded_targets()["pairs_" + mode] == 0


@pytest.mark.parametrize("path", ["direct", "runner"])
@pytest.mark.parametrize("mode", ["directed", "undirected"])
def test_nd_zero(path, mode):
    case = next(c for c in CASES if c["id"] == "pairs_" + mode)
    scores, _, _ = execute("nd", case, path)
    assert scores == {"neighbor_dissimilarity": 0.0}


def test_nd_evidence():
    assert list(FORMAL["theorems"]) == ["P1", "P2", "P3"]
    targets = recorded_targets()
    assert targets["permuted_1"] == 6
    assert targets["cloud_6"] == F(9, 2)
    answers = json.loads(EVIDENCE.read_text(encoding="utf-8"))["cases"]
    answers[0]["equal_counts"] = True
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(answers)


def test_nd_zero_is_exact():
    with pytest.raises(AssertionError, match="zero condition"):
        score_error(1e-16, F(0), 1e-14)
    with pytest.raises(AssertionError, match="zero condition"):
        score_error(0.0, F(1, 10**32), 1e-14)
    with pytest.raises(AssertionError, match="square root"):
        score_error(2.0, F(6), 1e-14)
    with pytest.raises(AssertionError, match="square root"):
        score_error(1.0 + 3 * np.spacing(1.0), F(1), 1e-14)


def check_layout(x, y, k, mode, target):
    case = dict(original=x, projection=y, k=k, graph_mode=mode)
    assert exact_case(case)[2] == target <= upper_squared(len(x), k, mode)
    score = neighbor_dissimilarity.measure(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), k=k, graph_mode=mode
    )
    score_error(score["neighbor_dissimilarity"], target, 1e-14)


@pytest.mark.parametrize("mode", ["directed", "undirected"])
def test_nd_sharp_one(mode):
    for n in range(2, 17):
        x = [[0] for _ in range(n)]
        y = [[(n - 1 - i) // 2] for i in range(n)]
        check_layout(x, y, 1, mode, F((n - 1) * (n - 2)))
    targets = recorded_targets()
    for n in (5, 6):
        assert targets[f"nd_max_{n}_{mode}"] == (n - 1) * (n - 2)


@pytest.mark.parametrize("mode", ["directed", "undirected"])
def test_nd_replication(mode):
    targets = recorded_targets()
    assert targets[f"nd_copies_2_{mode}"] == 2 * targets[f"nd_copies_1_{mode}"]
    for k in (1, 2, 3):
        data = DATA["nd_copies_1"]
        base = exact_case(dict(data, k=k, graph_mode=mode))[2]
        for m in (1, 2, 3, 8):
            x, y = (
                [[30 * a + v] for a in range(m) for (v,) in data[key]]
                for key in ("original", "projection")
            )
            check_layout(x, y, k, mode, m * base)


def test_nd_cycle_exclusion():
    # A directed four-cycle is a possible assignment of independent rank
    # rows but cannot arise with symmetric distances and index ties.
    assert edge_order([(1,), (2,), (3,), (0,)]) is None


@pytest.mark.parametrize("mode", ["directed", "undirected"])
def test_nd_small_maxima(mode):
    interior = {
        (4, 2): (F(4), F(5)),
        (5, 2): (F(13, 2), F(10)),
        (5, 3): (F(2), F(8, 3)),
    }
    for n in range(2, 6):
        for k in range(1, n):
            value, x, y = maximum(n, k, mode)
            if k == 1 or k == n - 1:
                assert value == upper_squared(n, k, mode)
            else:
                assert value == interior[n, k][int(mode == "undirected")]
            check_layout(x, y, k, mode, value)
