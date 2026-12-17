"""Joint constraints for bounded label-pair scores."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb

import pytest

from .lean_l_tnc import EVIDENCE, aggregate, exact_targets, recorded_targets


@pytest.mark.parametrize("classes", [2, 3, 4, 5, 6, 7, 8])
def test_balanced_unit_losses(classes):
    """The bound is attainable for unconstrained pair-score tables."""
    n = comb(classes, 2)
    x = [F(i < n // 2) for i in range(n)]
    y = [1 - a for a in x]
    counts, scores, lower = aggregate(x, y)
    assert sum(counts) == n
    assert sum(scores) == 1
    assert max(scores) == lower == F(n - n // 2, n)


def test_all_directions_four_classes():
    # For each of the six pairs, charge LT, charge LC or leave both alone.
    for changes in product((-1, 0, 1), repeat=6):
        x = [F(d > 0) for d in changes]
        y = [F(d < 0) for d in changes]
        counts, scores, lower = aggregate(x, y)
        assert counts == [changes.count(1), changes.count(-1)]
        assert scores == [F(6 - c, 6) for c in counts]
        assert max(scores) >= lower == F(1, 2)


def test_centroid_ties_and_pair_counts():
    targets = recorded_targets()
    for name, pair in {
        "lt_binary_strict": (1, 0),
        "lt_binary_dsc": (1, F(1, 2)),
        "lt_three_strict": (F(2, 3), F(2, 3)),
        "lt_three_dsc": (F(5, 6), F(5, 6)),
        "lt_four_dsc": (F(7, 9), F(5, 6)),
        "lt_six_strict": (F(11, 15), F(11, 15)),
    }.items():
        scores, _ = targets[name]
        assert (scores["label_trustworthiness"], scores["label_continuity"]) == pair


def test_author_example_is_outside_the_bounded_input_theorem():
    targets = recorded_targets()
    assert targets["lt_negative_author"][0]["label_trustworthiness"] == F(-1, 3)
    assert targets["lt_negative_dsc"][0]["label_trustworthiness"] == F(1, 3)
    cases = json.loads(EVIDENCE.read_text())["cases"]
    author = next(c for c in cases if c["id"] == "lt_negative_author")
    assert author["lower"] is None
    author["lower"] = "1"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(cases)


def test_domain():
    for x, y in [([], []), ([2], [2]), ([0], [-1]), ([0, 1], [1])]:
        with pytest.raises(ValueError):
            aggregate(x, y)


@pytest.mark.parametrize(
    "key,bad",
    [("pairs", 4), ("lower", "1/2"), ("sizes", [0, 0]), ("scores", ["1", "1"])],
)
def test_tampering(key, bad):
    answers = json.loads(EVIDENCE.read_text())["cases"]
    answers[0][key] = bad
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(answers)
