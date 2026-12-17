"""Joint zero-score grids and the two neighborhood pairing policies."""

import json
from fractions import Fraction as F

import numpy as np
import pytest

from zadu import ZADU
from zadu.measures import procrustes, topographic_product

from .lean_proc import EVIDENCE, exact_targets, recorded_targets
from .proc_grid import compressed_grid


@pytest.mark.parametrize("m", [3, 5, 21])
def test_joint_witness(m):
    data = compressed_grid(m)
    x, y = (np.array(data[key], float) for key in ("original", "projection"))
    k = m - 1
    assert np.array_equal(x[:, 0], y[:, 0])
    np.testing.assert_allclose(x[:, 1] / m**6, y[:, 1], atol=0, rtol=1e-15)

    def ids(z):
        d = ((z[:, None] - z[None, :]) ** 2).sum(axis=2)
        assert all(len(set(row)) == m * m for row in d)
        return d.argsort(axis=1)[:, 1:m]

    a, b = ids(x), ids(y)
    assert all(set(u).isdisjoint(v) for u, v in zip(a, b, strict=True))
    assert np.array_equal(x[a] - x[a[:, :1]], y[a] - y[a[:, :1]])
    # Supplying one ID list twice isolates the fit in the existing direct API.
    matched = procrustes.measure(x, y, k=k, knn_info=(a, a))["procrustes"]
    assert 0 <= matched < 1e-12
    targets = recorded_targets()
    assert targets[f"proc_grid_{m}_matched"][0]["procrustes"] == 0
    expected = targets[f"proc_grid_{m}"][0]["procrustes"]
    params = {} if k == 20 else {"k": k}
    specs = [{"id": name, "params": params} for name in ("proc", "topo")]
    results = ZADU(specs, x).measure(y)
    for p, t in (
        results,
        (
            procrustes.measure(x, y, **params),
            topographic_product.measure(x, y, **params),
        ),
    ):
        assert abs(F(p["procrustes"]) - expected) < F(1, 10**12)
        assert abs(t["topographic_product"]) < 1e-12


def test_all_cutoffs_on_compressed_grid():
    data = compressed_grid(5)
    x, y = (np.array(data[key], float) for key in ("original", "projection"))
    specs = [{"id": "topo", "params": {"k": k}} for k in range(1, len(x))]
    scores = ZADU(specs, x).measure(y)
    assert len(scores) == len(x) - 1
    assert all(abs(result["topographic_product"]) < 1e-12 for result in scores)


@pytest.mark.parametrize(
    "key", ["axis", "divisor", "min_energy", "matched", "released"]
)
def test_witness_drift(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    cases[0][key] = "1"
    with pytest.raises(ValueError, match="Exact Procrustes disagreement"):
        exact_targets(cases)


def test_one_neighbor_excluded():
    with pytest.raises(ValueError, match="at least two neighbors"):
        compressed_grid(2)
