"""Global midranks and changing nearest rows in repeated triples."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu import ZADU
from zadu.measures import spearman_rho

from .lean_srho import (
    EVIDENCE,
    centered,
    exact_targets,
    geometry,
    products,
    recorded_targets,
    score_error,
    signed_square,
)


def test_average_ties():
    # Ranks (3.5, 1, 3.5, 2, 5) have mean 3.
    assert centered([4, 0, 4, 1, 9]) == [1, -4, 1, -2, 4]
    with pytest.raises(ValueError, match="Constant"):
        products([1, 1, 1], [1, 2, 3])


@pytest.mark.parametrize("g", [2, 5, 10, 20, 50, 100])
def test_triples(g):
    x, y = (
        [[10 * i + a] for i in range(g) for a in offsets]
        for offsets in ((0, 1, 3), (0, 3, 1))
    )
    u, v = geometry(x), geometry(y)
    for i, j in zip(u["nearest"], v["nearest"], strict=True):
        assert len(i) == len(j) == 1 and i != j
    aa, bb, ab = products(u["squared"], v["squared"])
    assert aa == bb and ab < aa
    # A gap of k triples contributes six tie blocks of size g-k and
    # one of size 3(g-k). Each of the three internal lengths occurs g times.
    m = 3 * g * (3 * g - 1) // 2
    cubes = sum(k**3 for k in range(1, g))
    assert 3 * aa == m**3 - 3 * g**3 - 33 * cubes
    assert 2 * (aa - ab) == 4 * (8 * g**3 + 88 * cubes)
    expected = F(ab, aa)
    if g <= 20:
        assert recorded_targets()[f"srho_triples_{g}"] == signed_square(expected)
    else:
        x, y = np.array(x, dtype=float), np.array(y, dtype=float)
        direct = spearman_rho.measure(x, y)
        runner = ZADU([{"id": "srho"}], x).measure(y)[0]
        for result in (direct, runner):
            score_error(result["spearman_rho"], signed_square(expected), 1e-12)


def test_signed_comparison():
    assert score_error(-0.5, F(-1, 4), 1e-12) == 0
    with pytest.raises(AssertionError):
        score_error(0.5, F(-1, 4), 1e-12)


@pytest.mark.parametrize("key", ["products", "pairs", "projection"])
def test_changed_evidence(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    c = next(c for c in cases if c["id"] == "srho_triples_5")
    c[key] = None
    with pytest.raises(ValueError, match="Exact Spearman disagreement"):
        exact_targets(cases)
