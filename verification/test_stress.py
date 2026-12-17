"""The fixed-sample Stress extrema on exact one-dimensional inputs."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu import ZADU
from zadu.measures import non_metric_stress, scale_normalized_stress, stress

from .lean_stress import (
    EVIDENCE,
    KEYS,
    exact_targets,
    recorded_targets,
    score_error,
    squared,
)
from .reference.pairs import isotonic_error
from .stress_witness import spike


def test_simultaneous_extrema_through_100_rows():
    specs = [{"id": name} for name in KEYS]
    modules = (stress, scale_normalized_stress, non_metric_stress)
    for n in range(2, 101):
        data = spike(n, True, 1)
        x, y = (np.array(data[name], float) for name in ("original", "projection"))
        targets = squared(n, True, 1)
        runner = ZADU(specs, x).measure(y)
        for alias, module, scheduled in zip(KEYS, modules, runner, strict=True):
            for result in (module.measure(x, y), scheduled):
                value = result[KEYS[alias]]
                score_error(value, targets[alias], 1e-12)
                if alias != "stress":
                    assert 0 <= value < 1


def test_endpoints_and_scale():
    targets = recorded_targets()
    assert targets["stress_move_2"] == dict.fromkeys(KEYS, 0)
    assert targets["stress_move_5"] == {
        "stress": F(3, 2),
        "sn_stress": F(15, 16),
        "nm_stress": F(3, 5),
    }
    assert targets["stress_scale_1"] == dict.fromkeys(KEYS, 0)
    assert targets["stress_scale_1001"] == {
        "stress": 1000000,
        "sn_stress": 0,
        "nm_stress": 0,
    }


def test_tie_groups_determine_enumeration_cost():
    x = [0] * 6 + [1] * 5
    y = [1] * 6 + [0] * 5
    assert isotonic_error(x, y, False) == pytest.approx(30 / 11)
    with pytest.raises(ValueError, match="ten groups"):
        isotonic_error(x, y, True)
    with pytest.raises(ValueError, match="ten groups"):
        isotonic_error(list(range(11)), y, False)


@pytest.mark.parametrize("key", ["scale", "pairs", *KEYS])
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    row = cases[2]["squared"] if key in KEYS else cases[2]
    row[key] = "0"
    with pytest.raises(ValueError, match="Exact Stress disagreement"):
        exact_targets(cases)


@pytest.mark.parametrize("args", [(1, True, 1), (3, False, 0), (3, True, 2)])
def test_bad_input(args):
    with pytest.raises(ValueError):
        spike(*args)
    with pytest.raises(ValueError):
        squared(*args)


def test_tolerance_is_in_rooted_units():
    score_error(1e-13, F(0), 1e-12)
    with pytest.raises(AssertionError):
        score_error(1e-9, F(0), 1e-12)
