"""Cross-check the CPU training reductions against the full PyTorch graphs."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, _pair_cpu, make_spec

torch = pytest.importorskip("torch")

CASES = [
    ("stress", {}),
    ("sn_stress", {}),
    ("pr", {}),
    ("kl_div", dict(method="tsne", perplexity=10, scale="none")),
    ("kl_div", dict(method="sne", perplexity=10)),
    ("kl_div", dict(method="density", sigma=0.1)),
    ("dtm", dict(method="topoae", sigma=0.1)),
    ("dtm", dict(method="chazal", mass=0.13)),
]


def example(metric, params, n, dtype):
    rng = np.random.default_rng(42)
    runner = ZADU([make_spec(metric, **params)], rng.normal(size=(n, 5)))
    points = torch.tensor(rng.normal(size=(2, n)), dtype=dtype).T
    return runner, points.requires_grad_()


@pytest.mark.parametrize("metric,params", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_streaming_matches_graph(monkeypatch, metric, params, dtype):
    runner, y = example(metric, params, 513, dtype)
    # Force interleaved rows even on a single-threaded test host.
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    with torch.inference_mode():
        first = runner.loss(y)
    loss = runner.loss(y)
    assert torch.equal(loss, first)

    def streamed(node):
        return node is not None and (
            "Streaming" in type(node).__name__
            or any(streamed(source) for source, _ in node.next_functions)
        )

    assert streamed(loss.grad_fn)
    (gradient,) = torch.autograd.grad(-0.3 * loss, y)
    monkeypatch.setattr(_pair_cpu, "eligible", lambda _: False)
    expected = runner.loss(y)
    (reference,) = torch.autograd.grad(-0.3 * expected, y)
    tol = (
        dict(rtol=1e-9, atol=1e-11)
        if dtype == torch.float64
        else dict(rtol=2e-5, atol=2e-6)
    )
    torch.testing.assert_close(loss, expected, **tol)
    torch.testing.assert_close(gradient, reference, **tol)


@pytest.mark.parametrize("metric,params", CASES)
def test_directional_derivative_and_hessian(monkeypatch, metric, params):
    runner, y = example(metric, params, 128, torch.float64)
    direction = y.detach().sin()

    def derivatives():
        loss = runner.loss(y)
        (grad,) = torch.autograd.grad(loss, y, create_graph=True)
        (hvp,) = torch.autograd.grad((grad * direction).sum(), y)
        return grad, hvp

    (grad,) = torch.autograd.grad(runner.loss(y), y)
    with torch.no_grad():
        delta = 1e-6 * direction
        slope = (runner.loss(y + delta) - runner.loss(y - delta)) / 2e-6
    torch.testing.assert_close((grad * direction).sum(), slope, atol=1e-8, rtol=2e-7)
    actual, hvp = derivatives()
    torch.testing.assert_close(grad, actual, atol=1e-11, rtol=1e-9)
    monkeypatch.setattr(_pair_cpu, "eligible", lambda _: False)
    expected, ref_hvp = derivatives()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hvp, ref_hvp)


@pytest.mark.parametrize("metric,params", CASES)
def test_grid_ties_and_repeated_point(monkeypatch, metric, params):
    runner, _ = example(metric, params, 144, torch.float64)
    coords = torch.arange(12, dtype=torch.float64)
    y = torch.cartesian_prod(coords, coords)
    y[50] = y[51]
    y.requires_grad_()
    loss = runner.loss(y)
    (grad,) = torch.autograd.grad(loss, y)
    monkeypatch.setattr(_pair_cpu, "eligible", lambda _: False)
    expected = runner.loss(y)
    (ref,) = torch.autograd.grad(expected, y)
    torch.testing.assert_close(loss, expected, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(grad, ref, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("sampling", ["uniform_triplets", "legacy"])
def test_cadi_cache_uses_label_contents_and_excludes_pickle(sampling):
    runner, y = example(
        "cadi", dict(random_seed=42, sampling=sampling), 128, torch.float64
    )
    labels = np.arange(len(y)) % 4
    with torch.inference_mode():
        runner.loss(y, label=labels)
    cached = runner._cadi_target
    runner.loss(y, label=torch.tensor(labels)).backward()
    assert runner._cadi_target is cached
    labels[[0, 1]] = labels[[1, 0]]
    loss = runner.loss(y, label=labels)
    assert runner._cadi_target is not cached
    restored = pickle.loads(pickle.dumps(runner))
    assert not hasattr(restored, "_cadi_target")
    torch.testing.assert_close(loss, restored.loss(y, label=labels))
    runner.loss(y.float(), label=labels).backward()
    assert runner._cadi_target[1].keywords["targets"].dtype == torch.float32


@pytest.mark.parametrize("seed", [None, np.random.default_rng(42)])
def test_cadi_fresh_draws(seed):
    runner, y = example(
        "cadi", dict(random_seed=seed, n_triplets=100), 128, torch.float64
    )
    labels = np.arange(len(y)) % 4
    a, b = (runner.loss(y, label=labels) for _ in range(2))
    assert not hasattr(runner, "_cadi_target")
    assert a.item() != b.item()


@pytest.mark.parametrize("metric", ["stress", "sn_stress", "pr"])
def test_condensed_input_is_reused_and_never_mutated(metric, monkeypatch):
    from zadu.backends import NumpyResourceProvider
    from zadu.engine.resources import Space

    runner, y = example(metric, {}, 128, torch.float64)
    cache = runner._resource_cache.condensed_pairs(Space.ORIGINAL)
    original = cache.copy()

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected second pass through original distances")

    monkeypatch.setattr(NumpyResourceProvider, "condensed_distances", unexpected)
    runner.loss(y).backward()
    np.testing.assert_array_equal(cache, original)


@pytest.mark.parametrize("metric,params", CASES)
def test_torch_func_and_regular_backward_share_a_runner(metric, params):
    runner, y = example(metric, params, 128, torch.float64)
    expected = torch.func.grad(runner.loss)(y.detach())
    (actual,) = torch.autograd.grad(runner.loss(y), y)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
