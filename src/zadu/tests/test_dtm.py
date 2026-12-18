"""Numerical, cache and planning contracts of both DTM methods."""

import json
import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.backends.numpy_backend import NumpyResourceProvider
from zadu.kernels import dtm as kernel
from zadu.measures import distance_to_measure as dtm

X = np.array([[0.0, 0.0], [0, 1], [1, 1], [1, 0]])
Y = X * [2, 1]
KEY = "distance_to_measure"
CH = dict(method="chazal", mass=0.5)


def both(x=X, y=Y, **params):
    direct, info = dtm.measure(x, y, return_info=True, **params)
    obj = ZADU([make_spec("dtm", **params)], x, return_local=True)
    scores, local = obj.measure(y)
    assert scores == [direct] and local == [None]
    if info["method"] == "chazal":
        assert obj.last_run_info["metrics"][0]["dtm"] == info
    json.dumps(obj.last_run_info, allow_nan=False)
    return direct[KEY], info


def test_rectangle_and_raw_distances():
    assert both()[0] == pytest.approx(0, abs=1e-15)
    score, info = both(**CH)
    assert score == pytest.approx(0.5 - 1 / math.sqrt(10), abs=1e-15)
    assert info["original"]["diameter"] == math.sqrt(2)
    assert info["embedded"]["diameter"] == math.sqrt(5)
    for name in ("original", "embedded"):
        np.testing.assert_allclose(info[name]["distances"], 1 / math.sqrt(2))
    assert both(Y, X, **CH)[0] == score


def test_duplicates_are_separate_atoms_and_final_atom_is_fractional():
    x = np.array([0.0, 0.0, 1.0, 3.0])[:, None]
    y = np.array([0.0, 1.0, 2.0, 3.0])[:, None]
    score, info = both(x, y, method="chazal", mass=0.625)
    # First row uses 0, 0 and half of 1 in x and 0, 1 and half of 4 in y.
    assert info["original"]["distances"][0] == math.sqrt(0.2)
    assert info["embedded"]["distances"][0] == math.sqrt(1.2)
    assert score > 0
    assert both(x, y, **CH)[1]["original"]["distances"][0] == 0


def test_decimal_cutoff_and_adjacent_masses():
    x = np.r_[np.zeros(7), np.ones(93)][:, None]
    y = np.arange(100.0)[:, None]

    def distance(mass):
        return both(x, y, method="chazal", mass=mass)[1]["original"]["distances"][0]

    assert 100 * 0.07 > 7
    assert distance(0.07) == distance(np.nextafter(0.07, 0.0)) == 0
    assert distance(np.nextafter(0.07, 1.0)) > 0
    assert 0 < distance(np.nextafter(1.0, 0.0)) < 1


@pytest.mark.parametrize("sigma", [0.001, 0.01, 0.1, 1, 10])
@pytest.mark.parametrize(
    "x,y,sx,sy",
    [
        ([0, 1, 1, 3, 7, 9], [0, 1, 2, 4, 8, 16], 1e-190, 1),
        ([0, 1, 1, 3, 7, 9], [0, 1, 2, 4, 8, 16], 1e180, 1),
        ([0, 3, 1, 5, 9], [0, 1, 4, 7, 9], 1e-190, 1),
        ([0, 1, 2, 3, 4], [0, 3, 1, 5, 9], 1, 1e-190),
        ([0, 1, 3, 4, 5, 6], [0, 1, 3, 4, 5, 6], 1e-190, 1),
    ],
)
def test_extreme_coordinate_scales(x, y, sx, sy, sigma):
    x, y = np.array(x, dtype=float)[:, None], np.array(y, dtype=float)[:, None]
    expected = dtm.measure(x, y, sigma)[KEY]
    assert both(x * sx, y * sy, sigma=sigma)[0] == pytest.approx(
        expected, abs=1e-14, rel=0
    )


def test_separate_extreme_scales_and_overflowing_raw_diameter():
    score, info = both(X * 1e-200, Y * 1e200, **CH)
    assert score == pytest.approx(0.5 - 1 / math.sqrt(10))
    assert info["original"]["distances"][0] == pytest.approx(
        1e-200 / math.sqrt(2), abs=0
    )
    maximum = np.finfo(float).max
    x = np.array([-maximum, 0.0, maximum, 0.0])[:, None]
    score, info = both(x, Y, **CH)
    assert info["original"]["diameter"] is None
    assert info["original"]["exponent"] == 1024
    assert math.isfinite(score)


def test_mixed_magnitudes_preserve_short_rays_and_narrow_bandwidth():
    x = np.array([0.0, 1e-200, 1.0, 1e200])[:, None]
    _, info = both(x, Y, **CH)
    assert info["original"]["distances"][0] == pytest.approx(
        1e-200 / math.sqrt(2), rel=1e-14, abs=0
    )
    sigma = np.nextafter(0.0, 1.0)
    x = np.array([0.0, math.sqrt(sigma) / 2, 1.0])[:, None]
    _, info = both(x, X[:3], sigma=sigma)
    weights = np.array([1 + math.exp(-0.25)] * 2 + [1])
    np.testing.assert_allclose(
        info["original"]["density"], weights / weights.sum(), rtol=1e-15
    )


def test_cache_and_positional_compatibility():
    x = np.arange(4.0)[:, None]
    distances = tuple(cdist(a, a) for a in (x, Y))
    for matrix in distances:
        matrix.setflags(write=False)
    s, info = dtm.measure(x, Y, 0.3, distances, return_info=True)
    assert s == dtm.measure(x, Y, 0.3)
    p, q = (info[name]["density"] for name in ("original", "embedded"))
    assert s == dtm.measure(x, Y, 0.3, None, (p, q))
    assert dtm.measure(x, Y, distance_matrices=distances, **CH) == dtm.measure(
        x, Y, **CH
    )
    with pytest.raises(ValueError):
        dtm.measure(x, Y, 0.3, distances, (p, q))
    with pytest.raises(ValueError):
        dtm.measure(x, Y, densities=(p, q), **CH)


@pytest.mark.parametrize(
    "bad",
    [
        [1, 1, 1, 1],
        [0.0, 0.5, 0.25, 0.25],
        [0.5, 0.5, 0.1, -0.1],
        [np.inf] * 4,
        [np.nan] * 4,
        [0.5, 0.5],
        [[0.25]] * 4,
    ],
)
def test_reject_bad_mass_vectors(bad):
    with pytest.raises(ValueError):
        dtm.measure(X, Y, densities=(np.full(4, 0.25), bad))


@pytest.mark.parametrize(
    "bad",
    [
        np.eye(4),
        np.zeros((4, 4)),
        np.ones((4, 3)),
        np.full((4, 4), np.inf),
        -cdist(X, X),
        np.triu(cdist(Y, Y)),
    ],
)
def test_reject_bad_distance_matrices(bad):
    for p in ({}, CH):
        with pytest.raises(ValueError):
            dtm.measure(X, Y, distance_matrices=(cdist(X, X), bad), **p)


@pytest.mark.parametrize(
    "p",
    [
        {"method": "unknown"},
        {"method": None},
        {"method": "chazal"},
        {"mass": None},
        {"mass": 0.3},
        {**CH, "sigma": 0.1},
        {**CH, "sigma": None},
        *[{**CH, "mass": m} for m in (None, False, np.nan, np.inf, 0, 0.25, 1, 1.1)],
    ],
)
def test_bad_options_rejected_in_both_paths(p):
    with pytest.raises((ValueError, TypeError)):
        dtm.measure(X, Y, **p)
    with pytest.raises((ValueError, TypeError)):
        ZADU([make_spec("dtm", **p)], X)


@pytest.mark.parametrize("p", [{}, CH])
def test_zero_diameter_is_undefined(p):
    flat = np.zeros_like(X)
    for a, b in [(X, flat), (flat, Y)]:
        with pytest.raises(ValueError):
            dtm.measure(a, b, **p)
        with pytest.raises(ValueError):
            ZADU([make_spec("dtm", **p)], a).measure(b)
    with pytest.raises(ValueError):
        dtm.measure(X, flat, densities=(np.full(4, 0.25),) * 2, **p)


def test_planner_fuses_masses_and_keeps_density_separate(monkeypatch):
    calls = []
    real = kernel.profiles

    def track(points, masses, **kwargs):
        calls.append(masses)
        return real(points, masses, **kwargs)

    monkeypatch.setattr(kernel, "profiles", track)
    specs = [
        make_spec("dtm", **CH),
        make_spec("dtm", method="chazal", mass=0.625),
        make_spec("dtm", **CH),
        make_spec("dtm"),
        make_spec("kl_div"),
    ]
    obj = ZADU(specs, X)
    scores = obj.measure(Y)
    assert calls == [[0.5, 0.625]] * 2 and scores[0] == scores[2]
    assert obj.last_run_info["metrics"][0]["effective_params"] == CH
    assert obj.last_run_info["metrics"][3]["effective_params"] == dict(
        method="topoae", sigma=0.1
    )
    resources = obj.last_run_info["resources"]
    assert len(resources) == 6
    for r in resources:
        if r["kind"] == "density":
            assert r["consumer_indices"] == [3, 4]
        else:
            assert r["kind"] == "chazal_profile"
            assert r["consumer_indices"] == ([0, 2] if r["parameter"] == 0.5 else [1])
            assert r["details"]["fused_masses"] == [0.5, 0.625]
    assert obj.measure(X)[0][KEY] == 0
    assert len(calls) == 3


def test_block_budget_and_geodesic_matrix_reuse():
    spec = make_spec("dtm", **CH)
    n = len(X)
    budget = 2 * n * 8 + 16 * n
    with pytest.raises(MemoryError):
        ZADU([spec], X, execution=ExecutionConfig(memory_budget=budget - 1))
    obj = ZADU([spec], X, execution=ExecutionConfig(memory_budget=budget))
    assert obj.measure(Y) == [dtm.measure(X, Y, **CH)]
    assert all(
        r["kind"] == "chazal_profile" and r["details"]["block_rows"] == 1
        for r in obj.last_run_info["resources"]
    )
    matrices = NumpyResourceProvider.pairwise_geodesic_distance_matrix(X), cdist(Y, Y)
    expected = dtm.measure(X, Y, distance_matrices=matrices, **CH)
    for specs in [[spec], [spec, make_spec("stress")]]:
        runner = ZADU(specs, X, geodesic=True)
        assert runner.measure(Y)[0] == pytest.approx(expected, abs=1e-14)
