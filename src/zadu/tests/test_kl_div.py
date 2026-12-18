"""Forward KL from Moor et al., Hinton & Roweis, van der Maaten & Hinton.

Small independent examples use the original conditional/joint definitions.
"""

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.measures import kl_divergence as kl

X = np.array([0, 1, 3, 4, 6.0])[:, None]
Y = np.array([21, 20, 24, 25, 0.0])[:, None]
SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
KEY = "kl_divergence"
OPT = dict(method="tsne", perplexity=1.5, scale="optimal")


def both(x, y, **params):
    result, info = kl.measure(x, y, return_info=True, **params)
    obj = ZADU([make_spec("kl_div", **params)], x, return_local=True)
    (score,), (local,) = obj.measure(y)
    assert score == result and local is None
    assert obj.last_run_info["metrics"][0]["kl_div"] == info
    assert np.isfinite(score[KEY]) and score[KEY] >= 0
    return score[KEY], info


def test_density_cancellation_and_extreme_units():
    x = np.arange(3.0)[:, None]
    y = x.copy()
    y[2] += 1e-8
    for factor in (1, 1e180, 1e-190):
        value, info = both(x * factor, y)
        assert info == {"method": "density", "sigma": 0.1}
        assert value == pytest.approx(1.16919909e-18, rel=1e-6, abs=0)
    assert both(x, x)[0] == 0


def test_cache_contract_and_forward_kl():
    d = cdist(X, X), cdist(Y, Y)
    assert kl.measure(X, Y, 0.2, d) == kl.measure(X, Y, sigma=0.2)
    a = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    b = np.full(5, 0.2)
    assert kl.measure(X, Y, 0.1, None, (a, b))[KEY] == pytest.approx(
        0.6 * math.log(3) + 0.4 * math.log(0.5)
    )
    for bad in (a[:-1], a * 2, a * 0, -a, a * np.nan):
        with pytest.raises(ValueError):
            kl.measure(X, Y, densities=(bad, b))
    for bad in (d[0][1:], d[0] + 1, np.triu(d[0]), -d[0], d[0] * np.nan):
        with pytest.raises(ValueError):
            kl.measure(X, Y, distance_matrices=(bad, d[1]))
    with pytest.raises(ValueError):
        kl.measure(X, Y, 0.1, d, (a, b))
    with pytest.raises(ValueError):
        kl.measure(X, Y, densities=(a, b), **OPT)
    with pytest.raises(ValueError):
        kl.measure(X * 0, Y, densities=(a, b))
    tiny = np.nextafter(0.0, 1.0)
    assert kl.measure(X, Y, densities=(a, [tiny, 0.25, 0.25, 0.25, 0.25]))[KEY] > 400


def test_square_limits_and_conditional_sum():
    # Two equal sides have input mass 1/2 each. Output weights are e^-1,
    # e^-1, e^-2. SNE adds four row losses, while t-SNE pools all pairs.
    assert both(SQUARE, SQUARE, method="sne", perplexity=2)[0] == pytest.approx(
        4 * math.log(1 + math.exp(-1) / 2)
    )
    assert both(SQUARE, SQUARE, method="tsne", perplexity=2)[0] == pytest.approx(
        math.log(4 / 3)
    )
    for name, mult in [("sne", 4), ("tsne", 1)]:
        assert both(SQUARE, 0 * SQUARE, method=name, perplexity=2)[0] == pytest.approx(
            mult * math.log(1.5)
        )
        assert both(0 * SQUARE, 0 * SQUARE, method=name, perplexity=3)[0] < 1e-14


@pytest.mark.parametrize("factor", [1.0, 1e-200, 1e200])
def test_two_minima_and_square(factor):
    score, info = both(X * factor, Y * factor, **OPT)
    assert score == pytest.approx(0.8307969678323135, abs=1e-12, rel=0)
    assert info["location"] == "finite"
    assert info["alpha"] * factor == pytest.approx(0.0560677821, rel=1e-5)
    assert score <= info["unscaled"]
    k = math.exp(-0.75 * math.log(0.375) - 0.25 * math.log(0.25))
    score, info = both(
        SQUARE, SQUARE * factor, method="tsne", perplexity=k, scale="optimal"
    )
    assert score < 1e-12
    assert info["alpha"] * factor == pytest.approx(1, rel=1e-5)


def test_second_multimodal_case():
    # Six points from verification/lean/KL/Scale.lean
    x = np.repeat(2 * np.eye(3), 2, axis=0)
    x = np.hstack((x, x * np.tile([0.5, -0.5], 3)[:, None]))
    y = np.array([0, 11, 13, 14, 16, 17])[:, None]
    v, info = both(
        x, y, method="tsne", perplexity=104 / 100 ** (100 / 104), scale="optimal"
    )
    assert v == pytest.approx(1.335219101429486, abs=1e-12, rel=0)
    assert info["alpha"] == pytest.approx(0.0800157565, rel=1e-5)


def test_limits_with_and_without_duplicates():
    def opt(x, y, k):
        return both(x, y, method="tsne", scale="optimal", perplexity=k)

    assert opt(X, Y * 0, 1.5)[1]["location"] == "constant"
    assert opt(X, Y, 4)[1]["location"] == "zero"
    assert opt(X, Y * 1e-200, 4)[1]["location"] == "zero"
    for factor in (1.0, 1e8, 1e200):
        assert opt(SQUARE, SQUARE * factor, 2)[1]["location"] == "infinity"
    x = np.array([0, 0, 1, 1])[:, None]
    v, info = opt(x, x, 1)
    assert v == 0 and info["location"] == "infinity"
    assert opt(SQUARE, x, 2)[1]["location"] != "infinity"


@pytest.mark.parametrize(
    "params",
    [
        dict(method="other"),
        dict(perplexity=2),
        dict(method="sne"),
        dict(method="sne", scale="none", perplexity=2),
        dict(method="tsne", sigma=0.1, perplexity=2),
        dict(method="tsne", scale="bad", perplexity=2),
        *[
            dict(method="tsne", perplexity=k)
            for k in (0, 1, 1.99, 4, None, True, np.nan, np.inf)
        ],
    ],
)
def test_invalid(params):
    with pytest.raises((TypeError, ValueError)):
        kl.measure(SQUARE, SQUARE, **params)
    with pytest.raises((TypeError, ValueError)):
        ZADU([make_spec("kl_div", **params)], SQUARE).measure(SQUARE)


def test_mixed_dag_and_budget():
    specs = [make_spec("kl_div", method=m, perplexity=1.5) for m in ["sne", "tsne"]]
    specs += [make_spec("kl_div", **OPT), make_spec("kl_div"), make_spec("dtm")]
    obj = ZADU(specs, X)
    first = obj.measure(Y)
    resources = obj.last_run_info["resources"]
    for kind in ("conditional_probabilities", "kl_output"):
        (r,) = [r for r in resources if r["kind"] == kind]
        assert r["consumer_indices"] == [0, 1, 2]
    assert [r["consumer_indices"] for r in resources if r["kind"] == "density"] == [
        [3, 4]
    ] * 2
    assert obj.measure(Y * 2)[0] != first[0]
    assert obj.measure(Y) == first
    with pytest.raises(MemoryError):
        ZADU(specs, X, execution=ExecutionConfig(memory_budget=100))


def test_ambiguous_nearest_and_integer_entropy_plateau():
    from zadu.kernels import kl as kernel

    # 1 and 1 + 1e-20 round to the same squared distance.
    x = np.array([[0, 0], [1, 0], [1, 1e-10], [3, 0.0]])
    assert np.array_equal(kernel.conditional(x, 1)[0], [0, 1, 0, 0])
    x = np.array([0, 1e-190, 3e-190, 4e-190, 5e-190, 6e-190])[:, None]
    p = kernel.conditional(x, 2.0)
    np.testing.assert_allclose(p[4, [3, 5]], 0.5, rtol=0, atol=5e-14)
    assert np.all(p.diagonal() == 0)
    # A single space can contain gaps beyond the dynamic range of squaring.
    x = np.array([0, 1e-200, 2e-200, 1e200])[:, None]
    p = kernel.conditional(x, 2.5)
    from scipy.special import xlogy

    np.testing.assert_allclose(-xlogy(p, p).sum(1), math.log(2.5), atol=1e-12, rtol=0)


def test_histogram_error_and_search_exhaustion(monkeypatch):
    from zadu.kernels import kl_scale

    for u in (np.linspace(-10, 0, 5500), np.linspace(-1800, 0, 5500)):
        mass = np.linspace(1.0, 2.0, len(u))
        mass /= mass.sum()
        for zeros in (0, 12):
            fn = kl_scale._objective(u, mass, zeros, 0.0)
            for t in (-30.0, 2.0, 400.0, 1805.0):
                h = np.logaddexp(0.0, t + u)
                if not zeros:
                    h -= h.min()
                exact = mass @ h + math.log(zeros + np.exp(-h).sum())
                assert abs(fn(t) - exact) < 5e-11
    monkeypatch.setattr(kl_scale, "MAX_SPLITS", 0)
    with pytest.raises(ArithmeticError, match="budget"):
        kl.measure(X, Y, **OPT)


def test_default_perplexity_and_sne_extreme_output():
    x = np.arange(31.0)[:, None]
    v, info = both(x, x, method="tsne")
    assert info == dict(method="tsne", perplexity=30.0, scale="none")
    assert v == both(x, x, method="tsne", perplexity=30)[0]
    with pytest.raises(ArithmeticError):
        kl.measure(X, Y * 1e200, method="sne", perplexity=2.0)
    assert both(X, Y * 1e-200, method="sne", perplexity=2.0)[0] == pytest.approx(
        5 * math.log(2)
    )


def test_geodesic_resource_reuse_and_distinct_perplexities():
    x = SQUARE / 4
    specs = [make_spec("kl_div", method="tsne", perplexity=k) for k in (2.0, 3.0)]
    runner = ZADU(specs, x, geodesic=True)
    scores = runner.measure(SQUARE)
    other = ZADU([*specs, make_spec("stress")], x, geodesic=True)
    for a, b in zip(other.measure(SQUARE)[:2], scores, strict=True):
        # The dense distance cache stores lengths rather than squares.
        assert a == pytest.approx(b, abs=1e-14, rel=0)
    keys = [
        r
        for r in runner.last_run_info["resources"]
        if r["kind"] == "conditional_probabilities"
    ]
    assert [r["parameter"] for r in keys] == [2.0, 3.0]


def test_scale_makes_a_large_difference_at_small_embedding_units():
    k = math.exp(-0.75 * math.log(0.375) - 0.25 * math.log(0.25))
    # A fixed cap of 300 misses this minimizer by a factor of more than 30.
    value, info = both(
        SQUARE, SQUARE * 1e-4, method="tsne", perplexity=k, scale="optimal"
    )
    assert value < 1e-12 and info["unscaled"] > 0.01
    assert info["alpha"] == pytest.approx(10000.0, rel=1e-5)


def test_sne_only_row_workspace():
    x = np.arange(100.0)[:, None]
    config = ExecutionConfig(memory_budget=300000)
    assert (
        ZADU([make_spec("kl_div", method="sne")], x, execution=config).measure(x)[0][
            KEY
        ]
        > 0
    )
    with pytest.raises(MemoryError):
        ZADU([make_spec("kl_div", method="tsne")], x, execution=config)
