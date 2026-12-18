"""Exact cancellation versus nearest-neighbor preservation on planar grids."""

import json

import numpy as np
import pytest

from zadu import ZADU
from zadu.measures import topographic_product

from .lean_topo import EVIDENCE, exact_targets, nearest, nonunit_terms, recorded_targets
from .topo_grid import grid


@pytest.mark.parametrize("compact", [False, True])
def test_default_cutoff(compact):
    data = grid(21, compact)
    x, y = (np.array(data[key], float) for key in ("original", "projection"))
    assert nonunit_terms(21, compact) == 8372
    for result in (
        topographic_product.measure(x, y),
        ZADU([{"id": "topo"}], x).measure(y)[0],
    ):
        assert abs(result["topographic_product"]) < 1e-12


def test_every_cutoff():
    data = grid(4)
    x, y = (np.array(data[key], float) for key in ("original", "projection"))
    specs = [{"id": "topo", "params": {"k": k}} for k in range(1, len(x))]
    scores = ZADU(specs, x).measure(y)
    assert len(scores) == len(x) - 1
    for k, score in enumerate(scores, 1):
        assert abs(score["topographic_product"]) < 1e-12
        assert (
            abs(topographic_product.measure(x, y, k=k)["topographic_product"]) < 1e-12
        )


def test_disjoint_rows_and_columns():
    for m in range(2, 10):
        data = grid(m)
        for i in range(m * m):
            _, a = nearest(data["original"], i, m)
            _, b = nearest(data["projection"], i, m)
            assert set(a) == {j for j in range(m * m) if j % m == i % m} - {i}
            assert set(b) == {j for j in range(m * m) if j // m == i // m} - {i}
            assert set(a).isdisjoint(b)


@pytest.mark.parametrize("key", ["n", "ranks", "nonunit", "scale"])
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[-1][key] += 1
    with pytest.raises(ValueError, match="Exact grid disagreement"):
        exact_targets(cases)


def test_ties_and_invalid_grids():
    assert len(recorded_targets()) == 6
    with pytest.raises(ValueError, match="at least two"):
        grid(1)
    with pytest.raises(ValueError, match="Tied distances"):
        nearest([[0, 0], [1, 0], [-1, 0]], 0, 2)
