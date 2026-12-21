"""Conditional SNE KL and the Hinton & Roweis (2002) coordinate gradient."""

import pickle

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import entr, log_softmax, softmax, xlogy

from zadu import ZADU, make_spec

from .checks import DATA, read

torch = pytest.importorskip("torch")
KEY = "kl_divergence"
CASES = [c for c in read("fixtures/kl_div.json") if c["params"].get("method") == "sne"]


def runner_for(x, perplexity=3, **kwargs):
    return ZADU([make_spec("kl_div", method="sne", perplexity=perplexity)], x, **kwargs)


def conditional_reference(x, y, perplexity):
    """Solve interior perplexities independently, then apply equations 3-5."""
    p = np.zeros((len(x), len(x)))
    for i, point in enumerate(x):
        off = np.arange(len(x)) != i
        squared = ((x[off] - point) ** 2).sum(axis=1)

        def residual(beta, squared=squared):
            return entr(softmax(-beta * squared)).sum() - np.log(perplexity)

        beta = brentq(residual, 0, 1e5, xtol=1e-14)
        p[i, off] = softmax(-beta * squared)

    logits = -cdist(y, y, "sqeuclidean")
    np.fill_diagonal(logits, -np.inf)
    logq = log_softmax(logits, axis=1)
    diff = p - np.exp(logq)
    np.fill_diagonal(logq, 0)
    value = (xlogy(p, p) - p * logq).sum()
    delta = y[:, None, :] - y[None, :, :]
    gradient = 2 * np.einsum("ij,ijk->ik", diff + diff.T, delta)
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
    value, expected = conditional_reference(x, y, 3)
    loss = runner.loss(points)
    loss.backward()
    actual = points.grad.numpy()
    assert loss.item() == pytest.approx(value, rel=0, abs=1e-13)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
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


def test_ties_self_exclusion_and_sum():
    with pytest.raises(ValueError, match="perplexity"):
        runner_for(SQUARE, 1)
    runner = runner_for(SQUARE, 2)
    y = torch.tensor(SQUARE, requires_grad=True)
    # Two equally likely side neighbors and one zero-mass diagonal neighbor.
    assert runner.loss(y).item() == pytest.approx(4 * np.log1p(np.exp(-1) / 2))
    assert torch.autograd.gradcheck(runner.loss, (y,))
    flat = torch.zeros_like(y, requires_grad=True)
    loss = runner.loss(flat)
    assert loss.item() == pytest.approx(4 * np.log(1.5))
    loss.backward()
    assert not flat.grad.any()
    with pytest.raises(ValueError, match="coincide"):
        runner.optimize(init=flat)
    assert runner_for(np.zeros_like(SQUARE)).loss(flat).item() == 0


def test_small_positive_loss_and_scale_dependence():
    runner = runner_for(SQUARE)
    y = torch.tensor(SQUARE * 1e-4, requires_grad=True)
    loss = runner.loss(y)
    assert 0 < loss.item() < 1e-15
    assert torch.autograd.gradcheck(runner.loss, (y,), atol=1e-10)
    assert torch.autograd.gradgradcheck(runner.loss, (y,))
    assert runner.loss(y * 1e4).item() > 0.3


def test_large_gaps_with_positive_target_mass():
    runner = runner_for(SQUARE)
    y = torch.tensor(SQUARE * 100, requires_grad=True)
    # Direct exponentiation of every off-diagonal weight would give zero.
    loss = runner.loss(y)
    assert loss.item() == pytest.approx(runner.measure(y.detach().numpy())[0][KEY])
    loss.backward()
    assert torch.isfinite(y.grad).all()
    with pytest.raises(ValueError, match="finite range"):
        runner.loss(y * 1e200)


@pytest.mark.parametrize("scale", [1e200, 1e300])
def test_extreme_zero_mass_equal_distances_and_constant_feature(scale):
    runner = runner_for(SQUARE, 2)
    unit = torch.tensor(SQUARE, requires_grad=True)
    expected = runner.loss(unit)
    expected.backward()
    varied = torch.tensor(
        np.column_stack([SQUARE, np.full(4, scale)]), requires_grad=True
    )
    loss = runner.loss(varied)
    loss.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(varied.grad[:, :2], unit.grad)
    assert not varied.grad[:, 2].any()
    # Squared distances overflow, but a common row shift leaves Q uniform.
    simplex = torch.tensor(np.eye(4) * scale, requires_grad=True)
    value = runner.loss(simplex)
    assert value.item() == pytest.approx(4 * np.log(1.5))
    value.backward()
    small = torch.eye(4, dtype=torch.float64, requires_grad=True)
    runner.loss(small).backward()
    torch.testing.assert_close(simplex.grad / scale, small.grad)
    far = torch.tensor(SQUARE * scale, requires_grad=True)
    zero = runner.loss(far)
    zero.backward()
    assert zero.item() == 0 and not far.grad.any()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_and_dtype(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runner = runner_for(SQUARE, 2)
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    y = points @ weight
    loss = runner.loss(y)
    assert loss.device == y.device and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().cpu().numpy())[0][KEY], abs=2e-6
    )
    loss.backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0
    assert runner.loss(torch.tensor(SQUARE)).dtype == torch.float64


def test_geodesic_reuse_and_inference_first(monkeypatch):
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


def test_history_and_refinement():
    x = np.random.default_rng(42).normal(size=(40, 4))
    runner = ZADU([make_spec("kl_div", method="sne")], x)
    initial = x[:, :2].copy()
    final, h = runner.optimize(init=initial, steps=20, return_history=True)
    np.testing.assert_array_equal(initial, x[:, :2])
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 21
    assert h["loss"] == h[KEY]
    assert h[KEY][0] == pytest.approx(runner.measure(initial)[0][KEY])
    assert h[KEY][-1] == pytest.approx(runner.measure(final)[0][KEY])
    assert h[KEY][-1] < h[KEY][0]
