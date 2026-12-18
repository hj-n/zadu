"""Distance sharing must preserve the order of every row reduction."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.backends import numpy_backend
from zadu.measures import distance_to_measure, kl_divergence


@pytest.mark.parametrize("mixed", [False, True])
def test_triangular_distances_match_dense_and_fit_budget(monkeypatch, mixed):
    n = 525
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(n, 16)), rng.normal(size=(n, 2))
    x[:8] = x[8]
    y[:40] = y[40]
    specs = [make_spec("dtm"), make_spec("kl_div")]
    if mixed:
        specs += [make_spec("dtm", sigma=1e-310), make_spec("kl_div", sigma=0.25)]
        specs += [make_spec("dtm", method="chazal", mass=m) for m in (0.01, 0.125)]
    matrices = cdist(x, x), cdist(y, y)
    expected = []
    for s in specs:
        mod = distance_to_measure if s["id"] == "dtm" else kl_divergence
        expected.append(mod.measure(x, y, distance_matrices=matrices, **s["params"]))
    cells = []

    def track(a, b):
        cells.append(len(a) * len(b))
        return cdist(a, b)

    monkeypatch.setattr(numpy_backend, "cdist", track)
    runner = ZADU(specs, x)
    assert runner.measure(y) == expected
    assert n * n <= sum(cells) < 1.2 * n * n
    records = runner.last_run_info["resources"]
    for r in records:
        assert r["details"]["algorithm"] == "triangular_profiles"
        assert r["details"]["working_bytes"] <= n * n * 16
    cells.clear()
    assert runner.measure(y) == expected
    assert sum(cells) < 0.6 * n * n
    limited = ZADU(
        specs,
        x,
        execution=ExecutionConfig(
            memory_budget=runner.estimated_cache_bytes + 16 * n * 3
        ),
    )
    assert limited.measure(y) == expected
    assert all(
        r["details"]["block_rows"] == 3 for r in limited.last_run_info["resources"]
    )


def test_partial_chazal_matches_full_row_sort_on_fractional_cut():
    from zadu.kernels import dtm

    x = np.random.default_rng(0).integers(0, 9, (512, 3)).astype(float)
    masses = (0.01, 0.137)
    matrix = cdist(x, x)
    rows = np.sort(matrix)
    profiles = dtm.profiles(x, masses, matrix=matrix)
    for m in masses:
        np.testing.assert_array_equal(
            profiles[m].distances, dtm._rms(rows, *dtm._cut(len(x), m))
        )
        assert profiles[m].diameter == rows.max()
    np.testing.assert_array_equal(matrix, cdist(x, x))
