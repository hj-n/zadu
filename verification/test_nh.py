"""Finite checks for the NH class bounds, permutation model and invariances."""

import json
from fractions import Fraction as F
from itertools import product
from statistics import mean

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig
from zadu.measures import neighborhood_hit

from .checks import DATA
from .lean_common import implementation_error, positions
from .lean_nh import EVIDENCE, FORMAL, exact_case, exact_targets, recorded_targets


def runner(x, ks):
    return ZADU(
        [{"id": "nh", "params": {"k": k}} for k in ks],
        x,
        return_local=True,
        execution=ExecutionConfig(backend="numpy", dtype="float64"),
    )


@pytest.mark.parametrize("layout", [[0, 1, 3, 7], [0, 1, -1, 3], [0, 0, 1, 2], [0] * 4])
def test_binary_labels(layout):
    """Reuse the projected neighbor lists for all k and vary every label."""
    y = np.array(layout, dtype=float)[:, None]
    ks = range(1, 4)
    for labels in product(range(2), repeat=4):
        scores, rows = runner(y, ks).measure(y, label=np.array(labels))
        for k, score, local in zip(ks, scores, rows, strict=True):
            case = dict(projection=y.tolist(), k=k, labels=labels)
            value, fractions, baseline, shuffled = exact_case(case)
            assert baseline == shuffled
            for label, fraction in zip(labels, fractions, strict=True):
                size = labels.count(label)
                assert (
                    F(max(0, k - (4 - size)), k) <= fraction <= F(min(k, size - 1), k)
                )
            assert (value == 1) == all(v == 1 for v in fractions)
            assert (value == 0) == all(v == 0 for v in fractions)
            target = {"neighborhood_hit": value}, {"local_neighborhood_hit": fractions}
            direct = neighborhood_hit.measure(
                y, np.array(labels), k=k, return_local=True
            )
            implementation_error(*direct, target, 1e-14)
            implementation_error(score, local, target, 1e-14)


def test_minority_position_average():
    # The ten distinct assignments have equal multiplicity under the 10! permutations.
    data = DATA["nh_imbalance"]
    for k in range(1, 10):
        scores = [
            exact_case(dict(data, k=k, labels=[int(j == i) for j in range(10)]))[0]
            for i in range(10)
        ]
        assert mean(scores) == F(4, 5)
        if k == 9:
            assert set(scores) == {F(4, 5)}


def test_invariances():
    data = DATA["within_top"]
    a, b = (np.array(data[key], dtype=float) for key in ("original", "projection"))
    labels = np.array([0, 0, 1, 0, 1, 1])
    renamed = np.where(labels == 0, "red", "blue")
    x = np.arange(12.0).reshape(6, 2)
    ra, rb = (positions(data[key]) for key in ("original", "projection"))
    assert ra != rb
    for before, after in zip(ra, rb, strict=True):
        assert [0 < r <= 2 for r in before] == [0 < r <= 2 for r in after]
    (score,), (local,) = runner(x, [2]).measure(a, label=labels)
    for original, projection, names in [
        (x**2, a, labels),
        (x, b, labels),
        (x, a, renamed),
    ]:
        (other,), (points,) = runner(original, [2]).measure(projection, label=names)
        assert score == other
        np.testing.assert_array_equal(
            local["local_neighborhood_hit"], points["local_neighborhood_hit"]
        )


def test_nh_evidence():
    assert list(FORMAL["theorems"]) == ["P1", "P2", "P3", "P4"]
    targets = recorded_targets()
    assert targets["nh_tie_abc_1"][0]["neighborhood_hit"] == F(2, 3)
    assert targets["nh_tie_acb_1"][0]["neighborhood_hit"] == F(1, 3)
    assert targets["nh_single_1"][0]["neighborhood_hit"] == 1
    assert targets["nh_unique_1"][0]["neighborhood_hit"] == 0
    cases = json.loads(EVIDENCE.read_text(encoding="utf-8"))["cases"]
    cases[0]["shuffled"] = "999"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(cases)
