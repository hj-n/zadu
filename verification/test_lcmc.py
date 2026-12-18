"""Finite checks for the LCMC chance model, endpoints and cutoff ties."""

import json
from fractions import Fraction as F
from itertools import combinations
from statistics import mean

import pytest

from .lean_common import positions, recorded_cases
from .lean_lcmc import (
    EVIDENCE,
    FORMAL,
    SPEC,
    exact_case,
    exact_targets,
    inputs,
    recorded_targets,
)


@pytest.mark.parametrize("m", range(1, 11))
def test_uniform_subsets(m):
    for k in range(1, m + 1):
        a = set(range(k))
        counts = [len(a.intersection(b)) for b in combinations(range(m), k)]
        scores = [F(count, k) - F(k, m) for count in counts]
        assert F(sum(counts), len(counts)) == F(k * k, m)
        assert mean(scores) == 0
        assert min(scores) == F(max(0, 2 * k - m), k) - F(k, m) >= F(-1, 2)
        assert max(scores) == 1 - F(k, m)
        assert scores.count(max(scores)) == 1


def test_endpoints_and_symmetry():
    saved = recorded_targets()
    assert saved["only_neighbor"][0]["lcmc"] == saved["permuted_5"][0]["lcmc"] == 0
    assert saved["disjoint"][1]["local_lcmc"] == [F(-1, 2)] * 3
    assert saved["forced_overlap"][1]["local_lcmc"] == [F(-1, 6)] * 4
    for case in inputs():
        x, y = case["original"], case["projection"]
        score, rows, lo, hi = exact_case(case)
        assert (score, rows, lo, hi) == exact_case(dict(case, original=y, projection=x))
        assert lo <= min(rows) <= score <= max(rows) <= hi
        same_sets = all(
            (r <= case["k"]) == (s <= case["k"])
            for a, b in zip(positions(x), positions(y), strict=True)
            for r, s in zip(a, b, strict=True)
        )
        assert (score == hi) == same_sets


def test_membership_and_cutoff_ties():
    cases = {case["id"]: case for case in inputs()}
    same = cases["within_top"]
    assert positions(same["original"])[0][1:3] == [1, 2]
    assert positions(same["projection"])[0][1:3] == [2, 1]
    saved = recorded_targets()
    assert saved["within_top"][0]["lcmc"] == F(3, 5)
    for key in ("original", "projection"):
        a, b, c = cases["cutoff_abc"][key]
        assert cases["cutoff_acb"][key] == [a, c, b]
    assert saved["cutoff_abc"][0]["lcmc"] == F(1, 6)
    assert saved["cutoff_acb"][0]["lcmc"] == F(-1, 6)


def test_lcmc_evidence():
    assert list(FORMAL["theorems"]) == ["P1", "P2", "P3", "P4"]
    with pytest.raises(ValueError, match="Stale evidence"):
        recorded_cases(SPEC, "invalid")
    cases = json.loads(EVIDENCE.read_text(encoding="utf-8"))["cases"]
    cases[0]["lower"] = "999"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(cases)
