"""Sharp binary limits, preserved pair scores, and the two tie conventions."""

import json
from fractions import Fraction as F

import pytest

from .checks import DATA, execute
from .lean_dsc import EVIDENCE, assignments, exact_targets, recorded_targets
from .lean_l_tnc import pair_scores
from .reference.classes import dsc, label_scores


@pytest.mark.parametrize("m,n", [(1, 1), (1, 3), (3, 5), (3, 3), (100, 100)])
def test_binary_lower_bound(m, n):
    x = [[1 - 2 * m]] + [[1]] * (m - 1) + [[2 * n - 1]] + [[-1]] * (n - 1)
    labels = [0] * m + [1] * n
    centers, hits = assignments(x, labels, True)
    assert centers == [[-1], [1]]
    assert hits == [0, m]
    assert all(p[0] != 0 for p in x)
    assert dsc(x, labels, strict=True) == 2 / (m + n)


def test_same_centers_and_pair_scores():
    data = DATA["dsc_after"]
    x, y, labels = (data[key] for key in ("original", "projection", "labels"))
    assert DATA["dsc_before"]["projection"] == x
    assert DATA["dsc_before"]["labels"] == labels
    for points, hits in [(x, [1, 3, 5]), (y, [])]:
        centers, passed = assignments(points, labels, True)
        assert centers == [[0, 0], [2, 0], [0, 2]]
        assert passed == hits
        assert list(pair_scores(points, labels, True)) == [F(1, 2)] * 3
        for p, label in zip(points, labels, strict=True):
            ds = [sum((a - b) ** 2 for a, b in zip(p, v, strict=True)) for v in centers]
            assert len(set(ds)) == 3
            # The own center moves from nearest or farthest to the middle.
            rank = sorted(ds).index(ds[label])
            assert (rank == 1) == (points == y)
    expected = {"label_trustworthiness": 1, "label_continuity": 1}
    assert label_scores(x, y, labels, tie_method="strict")[0] == expected
    for path in ("direct", "runner"):
        case = {"dataset": "dsc_after", "params": {"cvm": "dsc"}}
        assert execute("l_tnc", case, path)[0] == expected


def test_tie_conventions():
    values = {k: v[0]["distance_consistency"] for k, v in recorded_targets().items()}
    assert values["dsc_tie_strict"] == values["dsc_renamed_strict"] == F(2, 3)
    assert values["dsc_tie_first_label"] == 1
    assert values["dsc_renamed_first_label"] == F(2, 3)
    assert values["dsc_coincident_strict"] == 0
    assert values["dsc_coincident_first_label"] == F(2, 3)
    # A tie between two farther rivals leaves a unique closest own center.
    assert dsc([[0], [-1], [1]], [0, 1, 2], strict=True) == 1


@pytest.mark.parametrize(
    "key,value", [("centers", []), ("hits", []), ("pairs", []), ("score", "0")]
)
def test_altered_evidence(key, value):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[0][key] = value
    with pytest.raises(ValueError, match="Exact DSC disagreement"):
        exact_targets(cases)
