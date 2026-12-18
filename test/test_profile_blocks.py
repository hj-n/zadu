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


def test_conditional_reuses_private_squared_distances(monkeypatch):
    from zadu.kernels import kl

    x = np.arange(60.0).reshape(20, 3)
    calls = []

    def track(*args):
        calls.append(cdist(*args))
        return calls[-1]

    matrix = cdist(x, x)
    copy = matrix.copy()
    reference = kl.conditional(x, 4, matrix)
    np.testing.assert_array_equal(matrix, copy)
    monkeypatch.setattr(kl, "cdist", track)
    monkeypatch.setattr(kl.dtm, "euclidean", lambda points: (points, 0, track))
    actual = kl.conditional(x, 4)
    assert len(calls) == 1 and actual is calls[0]
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual.diagonal(), np.zeros(len(x)))


def test_large_student_loss_without_triangle_indices(monkeypatch):
    from scipy.special import logsumexp

    from zadu.kernels import kl

    rng = np.random.default_rng(42)
    n = 525
    p = rng.random((n, n))
    p[:10, :10] = 0
    np.fill_diagonal(p, 0)
    p /= p.sum(axis=1, keepdims=True)
    geom = kl.geometry(rng.normal(size=(n, 2)))
    p.flags.writeable = geom.distances.flags.writeable = False
    i, j = np.triu_indices(n, 1)
    masses = (p[i, j] + p[j, i]) / n
    logs = -np.log1p(geom.distances[i, j])
    ref = kl._loss(masses, logs - logsumexp(logs))

    def fail(*args, **kwargs):
        pytest.fail("unnecessary quadratic index arrays")

    monkeypatch.setattr(np, "triu_indices", fail)
    value, _ = kl.tsne(p, geom, "none")
    assert value == pytest.approx(ref, abs=1e-14, rel=0)


def test_entropy_partition_only_when_near_plateau_is_possible(monkeypatch):
    from zadu.kernels import kl

    calls = []
    original = np.partition

    def track(a, kth):
        calls.append(kth)
        return original(a, kth)

    monkeypatch.setattr(np, "partition", track)
    for logarithmic in (False, True):
        for gap in (0.25, 1e-10):
            gaps = np.array([0.0, gap, 1.0, 1.25])
            with np.errstate(divide="ignore"):
                values = np.log(gaps) if logarithmic else gaps
            p = kl._fit(values, 2.0, logarithmic=logarithmic)
            p = p[p > 0]
            assert -(p @ np.log(p)) == pytest.approx(np.log(2.0), abs=1e-12)
    assert calls == [(1, 2), (1, 2)]


def test_symmetric_squared_distance_tiles_match_full_cdist():
    from zadu.kernels import kl

    rng = np.random.default_rng(42)
    points = rng.normal(size=(1031, 17))
    actual = kl._squared_rows(points)
    np.testing.assert_array_equal(actual, cdist(points, points, "sqeuclidean"))


@pytest.mark.parametrize("mixed", [False, True])
def test_profiles_reuse_unscaled_pairs_without_changing_scores(monkeypatch, mixed):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(525, 16)), rng.normal(size=(525, 2))
    x[:8] = x[8]
    specs = [make_spec("dtm"), make_spec("kl_div")]
    if mixed:
        specs += [
            make_spec("dtm", sigma=1e-310),
            make_spec("dtm", method="chazal", mass=0.075),
        ]
    pairs = [make_spec("pr"), make_spec("stress")]
    ref = ZADU(specs, x).measure(y) + ZADU(pairs, x).measure(y)

    def fail(*args):
        pytest.fail("profile recalculated a cached distance")

    monkeypatch.setattr(numpy_backend, "cdist", fail)
    runner = ZADU(specs + pairs, x)
    assert runner.measure(y) == ref
    records = runner.last_run_info["resources"]
    profiles = [r for r in records if r["kind"] in {"density", "chazal_profile"}]
    assert len(profiles) == 2 * (len(specs) - 1)
    assert all(r["details"]["source"] == "condensed_pairs" for r in profiles)
    assert all(r["details"]["distance_cells"] == 0 for r in profiles)
    assert all(r["consumer_count"] == 2 for r in profiles if r["parameter"] == 0.1)
    assert runner.measure(y) == ref


def test_profiles_ignore_pairs_in_other_units():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(257, 3))
    # Stress scales only varying columns. Density sees the constant too.
    x[:, 0] = 1.0
    x[:, 1:] *= 2.0**-410
    y = rng.normal(size=(257, 2))
    specs = [make_spec("dtm"), make_spec("kl_div")]
    runner = ZADU([*specs, make_spec("stress")], x)
    assert runner.measure(y)[:2] == ZADU(specs, x).measure(y)
    records = runner.last_run_info["resources"]
    orig = next(r for r in records if r["kind"] == "density" and r["space"] == "orig")
    assert orig["details"]["source"] == "points"
    assert orig["details"]["maximum_distance"] == cdist(x, x).max()


def test_integer_grid_profiles_match_dense_at_both_budgets():
    from zadu.kernels import dtm
    from zadu.measures.utils.pairwise_dist import distance_matrix_to_density

    x = np.random.default_rng(3).integers(-9, 10, (1031, 17)).astype(float)
    x[:10] = x[10]
    sigmas = (0.1, 1e-310)
    matrix = cdist(x, x)
    masses = (0.075,)
    expected = dtm.profiles(x, masses, matrix=matrix)
    full, profiles, info = dtm.triangular_profiles(x, sigmas, masses, 8 << 20)
    assert info["distance_method"] == "integer_grid"
    assert info["working_bytes"] <= 8 << 20
    np.testing.assert_array_equal(profiles[0.075].distances, expected[0.075].distances)
    small, info = numpy_backend.NumpyResourceProvider.blockwise_densities(
        x, sigmas, working_memory_bytes=1 << 20, geodesic=False
    )
    assert info["distance_method"] == "integer_grid"
    assert info["working_bytes"] <= 1 << 20
    for sigma in sigmas:
        ref = distance_matrix_to_density(matrix, sigma)
        np.testing.assert_array_equal(full[sigma], ref)
        np.testing.assert_array_equal(small[sigma], ref)

    x[0, 0] += 0.5
    assert (
        dtm.triangular_profiles(x, sigmas, (), 8 << 20)[2]["distance_method"] == "cdist"
    )
