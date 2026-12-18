"""SNC bounds and the observed-scale counterexample on fixed partitions."""

import json
from fractions import Fraction as F

import pytest

from .checks import DATA
from .lean_snc import EVIDENCE, exact_targets, recorded_targets
from .reference.snc import replay


def test_normalizers_and_direction():
    targets = recorded_targets()
    for mode, value in [("paper", F(-219, 7469)), ("theoretical", F(454, 485))]:
        assert targets[f"snc_five_{mode}"][0] == {
            "steadiness": value,
            "cohesiveness": 1,
        }
        assert targets[f"snc_five_swapped_{mode}"][0] == {
            "steadiness": 1,
            "cohesiveness": value,
        }


@pytest.mark.parametrize(
    "key", ["cross", "observed", "bound", "loss", "paper", "theoretical"]
)
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[0][key] = "0"
    with pytest.raises(ValueError, match="Exact SNC witness disagreement"):
        exact_targets(cases)


@pytest.mark.parametrize("alpha", [0.0001, 0.1, 1, 10, 1000])
def test_weighted_repeated_blocks(alpha):
    data = DATA["snc_five"]
    events = [
        (mode, list(range(5)), labels)
        for mode in ("steadiness", "cohesiveness")
        for labels in ([0, 0, 1, 2, 2], [0, 1, 1, 1, 1], [0, 0, 1, 2, 2])
    ]
    scores, _ = replay(
        data["original"], data["projection"], events, 3, alpha, "theoretical"
    )
    assert all(0 <= score <= 1 for score in scores.values())


def test_no_comparable_groups():
    data = DATA["snc_five"]
    with pytest.raises(ValueError, match="needs at least one pair"):
        replay(data["original"], data["projection"], [], 3, profile="theoretical")
