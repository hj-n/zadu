"""Public CADI contracts, seeded triples and full-population reductions."""

import math
from itertools import combinations

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.kernels.cadi import draw, layout
from zadu.measures import class_angular_distortion_index as cadi

KEY = "class_angular_distortion_index"
X = np.arange(6.0)[:, None]
Y = X[[1, 0, 2, 3, 4, 5]]
LABELS = np.array([0, 1, 1, 2, 2, 2])


def both(x=X, y=Y, labels=LABELS, **params):
    direct = cadi.measure(x, y, labels, **params)
    runner = ZADU([make_spec("cadi", **params)], x)
    assert runner.measure(y, label=labels) == [direct]
    assert set(direct) == {KEY}
    return direct[KEY]


def test_singleton_anchor_and_unequal_class_weights():
    # Only the triple (0, 1, 2) has nonzero unit loss.
    mass = layout(LABELS)[-1]
    assert mass.tolist() == [0, 4, 13]
    assert both(sampling="exact") == 1 / 13
    assert both(sampling="exact", scale="paper") == 4 / 13
    assert both(random_seed=17) == 16 / 240
    assert both(random_seed=17, sampling="legacy") == 18 / 60


@pytest.mark.parametrize(
    "mode,multiplier,expected",
    [
        (
            "uniform_triplets",
            40,
            [(2, 3, 4), (1, 5, 3), (0, 1, 2), (2, 4, 5), (0, 5, 3), (4, 1, 2)],
        ),
        (
            "legacy",
            10,
            [(1, 3, 4), (1, 3, 4), (4, 2, 1), (0, 3, 4), (0, 2, 1), (5, 2, 1)],
        ),
    ],
)
def test_seeded_prefix_auto_count_and_generator_consumption(mode, multiplier, expected):
    rng = np.random.default_rng(17)
    blocks = layout(LABELS)
    assert [draw(blocks, rng, mode == "legacy") for _ in expected] == expected
    p = dict(sampling=mode, random_seed=17)
    value = both(**p)
    assert value == both(**p, n_triplets=np.int64(len(X) * multiplier))
    generator = np.random.default_rng(17)
    runner = ZADU([make_spec("cadi", sampling=mode, random_seed=generator)], X)
    for _ in range(2):
        sample = cadi.measure(X, Y, LABELS, sampling=mode, random_seed=generator)
        assert runner.measure(Y, label=LABELS) == [sample]
    for _ in range(2 * len(X) * multiplier - len(expected)):
        draw(blocks, rng, mode == "legacy")
    assert generator.bit_generator.state == rng.bit_generator.state


def test_endpoint_ids_and_anchor_remain_aligned_after_class_sort():
    order = [3, 0, 2, 5, 1, 4]
    labels = np.array(["A", "B", "B", "C", "C", "C"])[order]
    assert both(X[order], Y[order], labels, sampling="exact") == 1 / 13
    blocks = layout(labels)
    rng = np.random.default_rng(17)
    for _ in range(100):
        i, j, k = draw(blocks, rng, False)
        assert labels[i] != labels[j] == labels[k] and j != k


@pytest.mark.parametrize("sampling", ["uniform_triplets", "exact", "legacy"])
def test_coincident_rays_and_scale(sampling):
    p = dict(sampling=sampling)
    if sampling != "exact":
        p.update(random_seed=7)
    x = X[:3]
    labels = LABELS[:3]
    assert both(x, np.array([[0.0], [0.0], [1.0]]), labels, **p) == (
        0.25 if sampling == "legacy" else 0.0
    )
    assert both(np.array([[0.0], [0.0], [1.0]]), x, labels, **p) == (
        0.25 if sampling == "legacy" else 0.0
    )
    if sampling != "legacy":
        assert both(scale="paper", **p) == 4 * both(**p)
        assert (
            both(x, np.array([[0.0], [-1.0], [1.0]]), labels, scale="paper", **p) == 4
        )


def test_exact_does_not_consume_randomness(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Unexpected RNG creation")

    monkeypatch.setattr(np.random, "default_rng", unexpected)
    assert both(sampling="exact") == 1 / 13


@pytest.mark.parametrize("d,e,m", [(3, 2, 20), (9, 2, 4), (2, 7, 5)])
def test_exact_multiple_anchors_against_explicit_triples(d, e, m):
    rng = np.random.default_rng(51)
    labels = np.repeat([0, 1, 2], [1, 3, m])
    x, y = [rng.normal(size=(len(labels), dim)) for dim in [d, e]]
    x[-1] = x[0]
    y[-2] = y[2]

    def cosine(z, i, j, k):
        a, b = z[j] - z[i], z[k] - z[i]
        product = math.hypot(*a) * math.hypot(*b)
        return a @ b / product if product else 1.0

    losses = [
        (cosine(x, i, j, k) - cosine(y, i, j, k)) ** 2 / 4
        for i in range(len(x))
        for j, k in combinations(range(len(x)), 2)
        if labels[i] != labels[j] == labels[k]
    ]
    assert both(x, y, labels, sampling="exact") == pytest.approx(
        math.fsum(losses) / len(losses), abs=1e-14, rel=0
    )


def test_tiled_zero_rays_and_near_identity():
    x = np.arange(601.0)[:, None]
    y = x.copy()
    y[1] = 0
    y[-1] *= -1
    labels = np.r_[0, np.ones(600)]
    assert both(x, y, labels, sampling="exact") == 598 / math.comb(600, 2)
    a = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    b = a.copy()
    b[1, 1] = 1e-10
    assert both(a, b, [0, 1, 1, 1], sampling="exact") == pytest.approx(
        1e-20 / 12, rel=1e-10, abs=0
    )


@pytest.mark.parametrize("magnitude", [np.nextafter(0.0, 1.0), np.finfo(float).max])
@pytest.mark.parametrize("sampling", ["exact", "uniform_triplets"])
def test_extreme_displacements(magnitude, sampling):
    x = np.array([[-magnitude, 0], [magnitude, 0], [0, magnitude]])
    y = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
    assert both(x, y, LABELS[:3], sampling=sampling) == pytest.approx(
        (1 + math.sqrt(0.5)) ** 2 / 4, abs=1e-15, rel=0
    )


@pytest.mark.parametrize(
    "params,exc",
    [
        ({"sampling": "unknown"}, ValueError),
        ({"sampling": None}, TypeError),
        ({"scale": "unknown"}, ValueError),
        ({"scale": False}, TypeError),
        ({"sampling": "exact", "random_seed": 0}, ValueError),
        ({"sampling": "exact", "n_triplets": 9}, ValueError),
        ({"sampling": "legacy", "scale": "paper"}, ValueError),
        ({"n_triplets": True}, TypeError),
        ({"n_triplets": 2**63}, ValueError),
    ],
)
def test_bad_options(params, exc):
    with pytest.raises(exc):
        cadi.measure(X, Y, LABELS, **params)
    with pytest.raises(exc):
        ZADU([make_spec("cadi", **params)], X)


@pytest.mark.parametrize("labels", [np.ones(6), np.arange(6)])
@pytest.mark.parametrize("mode", ["exact", "uniform_triplets", "legacy"])
def test_no_eligible_triples(labels, mode):
    with pytest.raises(ValueError):
        cadi.measure(X, Y, labels, sampling=mode)
    with pytest.raises(ValueError):
        ZADU([make_spec("cadi", sampling=mode)], X).measure(Y, label=labels)
