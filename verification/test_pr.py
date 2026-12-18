"""High Pearson correlation with complete loss of nearest-neighbor identity."""

import json
from fractions import Fraction as F

import pytest

from .lean_pr import EVIDENCE, enclosure, exact_targets, geometry, recorded_targets


def layouts(gap):
    x = [[0], [1], [3], [gap], [gap + 1], [gap + 3]]
    return geometry(x), geometry([x[i] for i in [0, 2, 1, 3, 5, 4]])


@pytest.mark.parametrize("gap", [F(5001, 1000), 6, 10, 100, 1000, 10**8])
def test_formula_and_neighbors(gap):
    x, y = layouts(gap)
    assert x["nearest"] == [[1], [0], [1], [4], [3], [4]]
    assert y["nearest"] == [[2], [2], [0], [5], [5], [3]]
    assert len(x["squared"]) == len(y["squared"]) == 15
    a = 9 * (gap - 2) ** 2
    expected = F(a, a + 80)
    assert enclosure(x["squared"], y["squared"]) == (expected, expected)
    if gap in (10, 100, 1000):
        assert recorded_targets()[f"pr_gap_{gap}"] == (expected, expected)


def test_separation_boundary():
    x, y = layouts(5)
    assert x["nearest"][2] == [1, 3]
    assert y["nearest"][1] == [2, 3]


@pytest.mark.parametrize("field", ["squared", "nearest", "maps"])
def test_witness_tampering(field):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    c = next(c for c in cases if c["id"] == "pr_gap_10")
    if field == "maps":
        c["maps"][0][0] = 2
    else:
        c["original"][field].pop()
    with pytest.raises(ValueError, match=r"geometry|nearest"):
        exact_targets(cases)
