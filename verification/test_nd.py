"""ND can be exactly zero after every point changes its nearest neighbor."""

import json
from fractions import Fraction as F

import pytest

from .checks import DATA, execute
from .lean_nd import (
    CASES,
    EVIDENCE,
    FORMAL,
    exact_targets,
    graph,
    recorded_targets,
    score_error,
)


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
def test_nd_released_zero(path):
    case = next(c for c in CASES if c["id"] == "pairs_undirected")
    scores, _, _ = execute("nd", case, path)
    assert scores == {"neighbor_dissimilarity": 0.0}


def test_nd_evidence():
    assert list(FORMAL["theorems"]) == ["P3"]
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
