"""Exact MRRE bounds and a realizable negative score for the 0.5.4 formula."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig
from zadu.measures import mean_relative_rank_error

from .lean_common import implementation_error, positions
from .lean_mrre import (
    EVIDENCE,
    FORMAL,
    exact_targets,
    exhaustive_max,
    recorded_targets,
)
from .mrre_witness import witness


def test_witness_rank_relation():
    data = witness()
    x, y = data["original"], data["projection"]
    for space in (x, y):
        for point in space:
            distances = {
                sum((u - v) ** 2 for u, v in zip(point, other, strict=True))
                for other in space
            }
            assert len(distances) == 30
    # Match the antecedent of the Lean theorem separately for each anchor.
    for a, b in zip(positions(y), positions(x), strict=True):
        assert b == [0 if r == 0 else 30 - r if r <= 12 else r - 12 for r in a]


@pytest.mark.parametrize("policy", ["theoretical", "paper"])
def test_witness_both_normalizations(policy):
    data = witness()
    x, y = (np.array(data[key], dtype=np.float64) for key in ("original", "projection"))
    using_paper = policy == "paper"
    params = {"normalization": "paper"} if using_paper else {}
    targets = recorded_targets()["paper_30" if using_paper else "paper_30_theoretical"]
    expected = F(-193310915, 17273270389) if using_paper else F(0)
    assert targets[0]["mrre_false"] == expected
    direct = mean_relative_rank_error.measure(x, y, return_local=True, **params)
    (scores,), (local,) = ZADU(
        [{"id": "mrre", "params": params}],
        x,
        return_local=True,
        execution=ExecutionConfig(backend="numpy", dtype="float64"),
    ).measure(y)
    for result, rows in (direct, (scores, local)):
        if using_paper:
            assert result["mrre_false"] < 0
            assert np.all(rows["local_mrre_false"] < 0)
        else:
            assert result["mrre_false"] == 0
            np.testing.assert_array_equal(rows["local_mrre_false"], 0)
        implementation_error(result, rows, targets, 1e-14)


def test_theoretical_extremes():
    assert list(FORMAL["theorems"]) == [f"P{i}" for i in range(1, 6)]
    answers = json.loads(EVIDENCE.read_text(encoding="utf-8"))["cases"]
    design = {c["id"]: c for c in answers if c["normalization"] == "theoretical"}
    assert design["paper_30"]["scores"][0] == "0"
    assert design["paper_30"]["rows"][0] == ["0"] * 30
    assert design["only_neighbor"]["scores"] == ["1", "1"]
    assert design["only_neighbor"]["divisor"] == "0"
    for case in design.values():
        assert all(0 <= F(v) <= 1 for row in case["rows"] for v in row)
    answers[1]["divisor"] = "999"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(answers)


@pytest.mark.parametrize("n", range(2, 9))
def test_cut_bound_against_exhaustive_search(n):
    for k in range(1, n):
        best = max(
            sum(F(abs(n - 2 * r) if r <= m else m, r) for r in range(1, k + 1))
            for m in range(k + 1)
        )
        assert best == exhaustive_max(n, k)
