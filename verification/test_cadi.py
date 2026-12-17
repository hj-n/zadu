"""Sharp CADI bounds for an exhaustive pair mean, independent of sampling."""

import json
from fractions import Fraction as F
from math import comb

import numpy as np
import pytest

from .cadi_witness import line
from .lean_cadi import EVIDENCE, KEY, exact_targets, recorded_targets
from .reference import calculate


@pytest.mark.parametrize("m", [2, 3, 4, 5, 10, 99, 100])
def test_sharp(m):
    upper = F(m * m // 4, comb(m, 2))
    assert recorded_targets()[f"cadi_max_{m}"] == ({KEY: upper}, {})
    for split, expected in ((True, upper), (False, F(0))):
        data = line(m, split)
        for key in ("original", "projection"):
            assert len({x for (x,) in data[key]}) == m + 1
        score, _ = calculate("cadi", data, {"sampling": "exact"})
        assert score[KEY] == float(expected)


@pytest.mark.parametrize("m", [3, 4, 7, 12])
def test_two_dimensions_of_input_can_differ(m):
    rng = np.random.default_rng(m)
    for d, e in [(7, 2), (2, 3), (3, 1)]:
        x, y = (rng.normal(size=(m + 1, k)) for k in (d, e))
        data = dict(original=x, projection=y, labels=[0] + [1] * m)
        score, _ = calculate("cadi", data, {"sampling": "exact"})

        def cosines(z):
            v = z[1:] - z[0]
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            return v @ v.T

        loss = (cosines(x) - cosines(y)) ** 2 / 4
        value = loss[np.triu_indices(m, 1)].mean()
        assert 0 <= value <= (m * m // 4) / comb(m, 2)
        assert abs(score[KEY] - value) < 1e-12


@pytest.mark.parametrize("key", ["pairs", "loss", "mean"])
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[-1][key] = "0"
    with pytest.raises(ValueError, match="Exact CADI disagreement"):
        exact_targets(cases)
