"""Small signed in-circle tests, exact area shares and the two GI scores."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu.measures import gap_index

from .checks import DATA
from .lean_gi import EVIDENCE, exact_targets, recorded_targets
from .reference.gap import empty_circles, reference


@pytest.mark.parametrize("slope", [3, 10, 31, 10000])
def test_flip(slope):
    first, second = [f"gi_flip_{slope}_{d}" for d in ("ac", "bd")]
    x = DATA[first]["original"]
    assert x == DATA[second]["original"]
    y, z = [DATA[k]["projection"] for k in (first, second)]
    assert empty_circles(y) == ((0, 1, 2), (0, 2, 3))
    assert empty_circles(z) == ((0, 1, 3), (1, 2, 3))
    c = z[2][0]
    assert np.array_equal(np.subtract(z, y), [[0, 0], [0, 0], [2, 0], [0, 0]])
    assert F(2, c) < F(1, 100000)
    assert x[1][0] == c - z[1][0]
    assert z[1][0] ** 2 + z[1][1] ** 2 == (c - 1) * z[1][0]
    targets = recorded_targets()
    for key, points in ((first, y), (second, z)):
        expected = 0 if key == first else F(c - 2 * z[1][0], c - z[1][0])
        assert targets[key][0]["gap_index"] == expected
        # The public example uses unit-width coordinates.
        result = gap_index.compute(np.array(x) / c, np.array(points) / c)
        assert abs(F(result.score) - expected) < F(1, 10**12)
        assert {tuple(sorted(face)) for face in result.triangles} == set(
            empty_circles(points)
        )


@pytest.mark.parametrize("k", [2, 4, 10, 100])
def test_bound_attained(k):
    key = f"gi_bound_{k}"
    x, y = DATA[key]["original"], DATA[key]["projection"]
    score, rows = reference(x, y, empty_circles(y))
    assert min(q for _, q, _ in rows.values()) == F(1, k)
    assert score == F(2 * (k - 1), 2 * k - 1)
    assert recorded_targets()[key][0]["gap_index"] == score


def test_floor_strictly_attenuates():
    targets = recorded_targets()
    assert (
        0
        < targets["thin_share_3"][0]["gap_index"]
        < targets["thin_share_4"][0]["gap_index"]
    )


@pytest.mark.parametrize("key", ["faces", "p", "q", "tv", "paper", "released", "bound"])
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[-1][key] = "0"
    with pytest.raises(ValueError, match="Exact GI disagreement"):
        exact_targets(cases)
