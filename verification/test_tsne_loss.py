"""Fixed-scale t-SNE KL against independent ordered pairs and Eq. 5."""

import pickle

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import entr, softmax, xlogy

from zadu import ZADU, make_spec

from .checks import DATA, read

torch = pytest.importorskip("torch")
KEY = "kl_divergence"
CASES = [
    c
    for c in read("fixtures/kl_div.json")
    if c["params"].get("method") == "tsne"
    and c["params"].get("scale", "none") == "none"
]


def runner_for(x, perplexity=3, **kwargs):
    return ZADU(
        [make_spec("kl_div", method="tsne", perplexity=perplexity)], x, **kwargs
    )


def ordered_reference(x, y, perplexity):
    """Interior bandwidth solution and van der Maaten & Hinton (2008), Eqs. 4 and 5."""
    conditional = np.zeros((len(x), len(x)))
    for i, point in enumerate(x):
        off = np.arange(len(x)) != i
        squared = ((x[off] - point) ** 2).sum(axis=1)

        def residual(beta, squared=squared):
            return entr(softmax(-beta * squared)).sum() - np.log(perplexity)

        beta = brentq(residual, 0, 1e5, xtol=1e-14)
        conditional[i, off] = softmax(-beta * squared)
    p = (conditional + conditional.T) / (2 * len(x))
    delta = y[:, None, :] - y[None, :, :]
    weights = 1 / (1 + (delta**2).sum(axis=2))
    np.fill_diagonal(weights, 0)
    q = weights / weights.sum()
    value = (xlogy(p, p) - xlogy(p, q)).sum()
    gradient = 4 * np.einsum("ij,ijk->ik", (p - q) * weights, delta)
    return value, gradient


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    runner = ZADU([make_spec("kl_div", **case["params"])], data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(case["expected"][KEY], rel=0, abs=1e-12)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], rel=0, abs=1e-12
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


def test_formula_and_numerical_gradients():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    runner = runner_for(x)
    points = torch.tensor(y, requires_grad=True)
    value, expected = ordered_reference(x, y, 3)
    loss = runner.loss(points)
    loss.backward()
    actual = points.grad.numpy()
    assert loss.item() == pytest.approx(value, rel=0, abs=1e-14)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-14)
    assert torch.autograd.gradcheck(runner.loss, (points,), atol=1e-8, rtol=1e-6)
    assert torch.autograd.gradgradcheck(runner.loss, (points,))
    numerical = np.zeros_like(y)
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-5
        plus = runner.measure(y + h)[0][KEY]
        minus = runner.measure(y - h)[0][KEY]
        numerical[index] = (plus - minus) / (2 * h[index])
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-9)


SQUARE = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])


def test_ties_zero_mass_and_collapse():
    with pytest.raises(ValueError, match="perplexity"):
        runner_for(SQUARE, 1)
    runner = runner_for(SQUARE, 2)
    y = torch.tensor(SQUARE, requires_grad=True)
    assert runner.loss(y).item() == pytest.approx(np.log(4 / 3))
    assert torch.autograd.gradcheck(runner.loss, (y,))
    flat = torch.zeros_like(y, requires_grad=True)
    loss = runner.loss(flat)
    assert loss.item() == pytest.approx(np.log(1.5))
    loss.backward()
    assert not flat.grad.any()
    with pytest.raises(ValueError, match="coincide"):
        runner.optimize(init=flat)
    # A uniform P is valid at the upper endpoint even for constant X.
    uniform = runner_for(np.zeros_like(SQUARE))
    assert uniform.loss(flat).item() == 0
    final, h = uniform.optimize(init=SQUARE, steps=3, return_history=True)
    assert h[KEY][-1] == pytest.approx(uniform.measure(final)[0][KEY])


def test_small_positive_loss_and_scale_dependence():
    k = np.exp(-0.75 * np.log(0.375) - 0.25 * np.log(0.25))
    runner = runner_for(SQUARE, k)
    y = torch.tensor(SQUARE, requires_grad=True)
    assert 0 <= runner.loss(y).item() < 1e-25
    assert runner.loss(y * 1e-4).item() > 0.01
    near = y * (1.0 + 1e-8)
    loss = runner.loss(near)
    assert 0 < loss.item() < 1e-16
    assert torch.autograd.gradcheck(runner.loss, (near,), atol=1e-10)
    assert torch.autograd.gradgradcheck(runner.loss, (near,))


@pytest.mark.parametrize("factor", [1e-300, 1.0, 1e200, 1e308])
def test_mixed_scales_and_coincident_points(factor):
    runner = runner_for(SQUARE, 2)
    y = torch.tensor(
        [[factor], [-factor], [1.0], [1.0]], dtype=torch.float64, requires_grad=True
    )
    loss = runner.loss(y)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], abs=1e-12, rel=0
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_and_dtype(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runner = runner_for(SQUARE, 2)
    data = torch.tensor(SQUARE, device=device, dtype=torch.float32)
    weight = torch.eye(2, device=device, requires_grad=True)
    y = data @ weight
    loss = runner.loss(y)
    assert loss.device == y.device and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(np.log(4 / 3), abs=1e-6)
    loss.backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0
    assert runner.loss(torch.tensor(SQUARE)).dtype == torch.float64


def test_reuse_geodesic_fit_and_recompute_embedding(monkeypatch):
    from zadu.kernels import kl

    runner = runner_for(SQUARE / 4, 2, geodesic=True)
    monkeypatch.setattr(
        kl, "conditional", lambda *args: pytest.fail("unexpected refit")
    )
    with torch.inference_mode():
        runner.loss(torch.tensor(SQUARE))
    target = runner._kl_target
    y = torch.tensor(SQUARE, requires_grad=True)
    for moved in (y, 2 * y, y.flip(1) + 2):
        loss = runner.loss(moved)
        assert runner._kl_target is target
        assert loss.item() == pytest.approx(
            runner.measure(moved.detach().numpy())[0][KEY], abs=1e-12, rel=0
        )
        loss.backward()
    restored = pickle.loads(pickle.dumps(runner))
    assert not hasattr(restored, "_kl_target")
    torch.testing.assert_close(restored.loss(y), runner.loss(y))


def test_unsupported_optimal_scale_still_scores():
    spec = make_spec("kl_div", method="tsne", perplexity=2, scale="optimal")
    runner = ZADU([spec], SQUARE)
    assert np.isfinite(runner.measure(SQUARE)[0][KEY])
    with pytest.raises(NotImplementedError, match="method='tsne'"):
        runner.loss(torch.tensor(SQUARE))
    with pytest.raises(NotImplementedError, match="scale='none'"):
        runner.optimize()


def test_refinement_and_history():
    x = np.random.default_rng(42).normal(size=(40, 4))
    runner = ZADU([make_spec("kl_div", method="tsne", scale="none")], x)
    initial = x[:, :2].copy()
    final, h = runner.optimize(init=initial, steps=20, return_history=True)
    np.testing.assert_array_equal(initial, x[:, :2])
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 21
    assert h["loss"] == h[KEY]
    assert h[KEY][0] == pytest.approx(runner.measure(initial)[0][KEY])
    assert h[KEY][-1] == pytest.approx(runner.measure(final)[0][KEY])
    assert h[KEY][-1] < h[KEY][0]


def test_float32_nearly_uniform_weights():
    # A long reduction of near-ones can erase the change in log Z.
    x = np.random.default_rng(42).normal(size=(1000, 2))
    runner = runner_for(x, len(x) - 1)
    y = torch.tensor(x * 1e-3, dtype=torch.float32)
    expected = runner.measure(y.numpy())[0][KEY]
    assert 0 < expected < 1e-10
    assert runner.loss(y).item() == pytest.approx(expected, rel=0.1, abs=0)
