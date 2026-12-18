"""Cross-metric checks using identical ranks for every term."""

import json
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig

from .checks import DATA
from .lean_ca_tnc import EVIDENCE, exact_case, exact_targets, inputs, recorded_targets


@pytest.mark.parametrize("layout", ["ca_rectangle", "ca_reverse"])
def test_witness(layout):
    data = DATA[layout]
    x, y = (np.array(data[key], dtype=float) for key in ("original", "projection"))
    spec = [
        {"id": name, "params": {"k": 1}} for name in ("tnc", "ca_tnc", "nh", "lcmc")
    ]
    tnc, ca, nh, lcmc = ZADU(
        spec, x, execution=ExecutionConfig(backend="numpy", dtype="float64")
    ).measure(y, label=np.array(data["labels"]))
    expected = int(layout == "ca_rectangle")
    assert tnc == {"trustworthiness": 0, "continuity": 0}
    assert ca == {"ca_trustworthiness": expected, "ca_continuity": expected}
    assert nh == {"neighborhood_hit": expected}
    assert lcmc["lcmc"] == pytest.approx(-1 / 3, abs=1e-15, rel=0)


@pytest.mark.parametrize("k,ties", list(product((1, 2), ("index", "expected"))))
def test_binary_labels(k, ties):
    for labels in product(range(2), repeat=4):
        for x, y in [([0, 1, 7, 9], [0, 7, 1, 9]), ([0, 0, 1, 2], [0, 1, 0, 2])]:
            result = exact_case(
                dict(
                    k=k,
                    ties=ties,
                    labels=labels,
                    original=[[v] for v in x],
                    projection=[[v] for v in y],
                )
            )
            t, c = result["ordinary"]
            a, b = result["scores"]
            ar, br = result["reverse"]
            assert t == a + br - 1 and c == b + ar - 1
            assert 0 <= t <= a <= 1 and 0 <= c <= b <= 1
            gain = result["nh"][1] - result["nh"][0]
            assert gain <= 1 - result["qnx"]
            assert (a == b == 1) == (gain == 1 - result["qnx"])


def test_matching_priorities():
    cases = {c["id"]: exact_case(c) for c in inputs()}
    fixed = cases["ca_coincident_released"]
    random = cases["ca_coincident_expected"]
    assert fixed["nh"] == [F(1, 2)] * 2
    assert random["nh"] == [F(1, 3)] * 2
    assert fixed["qnx"] == random["qnx"] == 1
    assert fixed["scores"] == random["scores"] == [1, 1]
    assert cases["tied_3"]["qnx"] == F(4, 5)
    assert cases["tied_5"]["qnx"] == F(5, 6)


def test_checked_evidence():
    assert set(recorded_targets()) == {c["id"] for c in inputs()}
    answers = json.loads(EVIDENCE.read_text())["cases"]
    answers[0]["rows"][1][0] = "-1"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(answers)
