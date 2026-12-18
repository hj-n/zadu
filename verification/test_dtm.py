"""Numerical checks for the DTM bounds and the four-point witness."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as F

import pytest

from .checks import DATA
from .lean_dtm import (
    EVIDENCE,
    exact_profile,
    exact_targets,
    exp_bounds,
    inputs,
    recorded_targets,
    score_error,
    sqrt_bounds,
)


@pytest.mark.parametrize("x", [F(0), F(-1, 103), F(-1), F(-151, 7), F(-1000)])
def test_kernel_enclosures(x):
    lo, hi = exp_bounds(x)
    with localcontext() as ctx:
        ctx.prec = 85
        observed = F((Decimal(x.numerator) / x.denominator).exp())
    assert 0 <= lo <= observed <= hi <= 1
    assert hi - lo < F(1, 10**40)


@pytest.mark.parametrize("x", [F(0), F(1, 4), F(1, 3), F(1, 2), F(1)])
def test_square_root_enclosures(x):
    lo, hi = sqrt_bounds(x)
    assert 0 <= lo <= hi
    assert lo**2 <= x <= hi**2
    assert hi - lo <= F(1, 10**45)


def test_all_bounds():
    targets = recorded_targets()
    for c in inputs():
        n = len(c["original"])
        p = F(c["numerator"], c["denominator"])
        lo, hi = targets[c["id"]]
        assert 0 <= lo <= hi
        if c["method"] == "topoae":
            # Use the upper endpoint of L to get a lower bound on the cap.
            L = 1 + (n - 1) * exp_bounds(-1 / p)[1]
            assert hi <= 2 * (n - L) / (n + L) < 2
        else:
            assert hi <= sqrt_bounds(1 - 1 / (n * p))[1]
    assert targets["exchange"][0] > 1


def test_tetrahedron_and_duplicates():
    targets = recorded_targets()
    for name in ("default", "narrow", "wide"):
        assert targets["tetrahedron_" + name][0] == 0
    data = DATA["dtm_tetrahedron"]
    for m in [F(251, 1000), F(3, 8), F(1, 2), F(3, 4)]:
        a = 4 * m
        assert exact_profile(data["original"], "chazal", m) == [1 - 1 / a] * 4
        assert exact_profile(data["projection"], "chazal", m) == [max(0, 1 - 2 / a)] * 4
    assert targets["tetrahedron_fractional"] == sqrt_bounds(F(1, 3))
    assert targets["tetrahedron_two"] == sqrt_bounds(F(1, 2))
    assert targets["tetrahedron_three"][1] < sqrt_bounds(F(2, 3))[0]


def test_invalid_domain_and_tampering():
    for m in [F(0), F(1, 4), F(1)]:
        with pytest.raises(ValueError, match="Invalid mass"):
            exact_profile(DATA["dtm_tetrahedron"]["original"], "chazal", m)
    with pytest.raises(ValueError, match="Zero diameter"):
        exact_profile([[0], [0]], "topoae", F(1, 10))
    with pytest.raises(AssertionError):
        score_error(0.0, (F(0), F(1, 10)), 1e-12)
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[0]["original"][0][0] = "-1"
    with pytest.raises(ValueError, match="Exact profile disagreement"):
        exact_targets(cases)
