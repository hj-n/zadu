"""Differentiable TopoAE density L1 and its nonsmooth points."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .density_reference import density_reference, masses

torch = pytest.importorskip("torch")
KEY = "distance_to_measure"
CASES = [
    c
    for c in read("fixtures/dtm.json")
    if c["params"].get("method", "topoae") == "topoae"
]


def runner_for(x, **kwargs):
    return ZADU([make_spec("dtm")], x, **kwargs)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    runner = ZADU([make_spec("dtm", **case["params"])], data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(case["expected"][KEY], rel=0, abs=1e-14)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], rel=0, abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("sigma", [0.01, 0.1, 1.0])
def test_formula_and_numerical_gradients(sigma):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    runner = ZADU([make_spec("dtm", method="topoae", sigma=sigma)], x)
    points = torch.tensor(y, requires_grad=True)
    value, expected = density_reference(masses(x, sigma), y, sigma, l1=True)
    loss = runner.loss(points)
    loss.backward()
    actual = points.grad.numpy()
    assert loss.item() == pytest.approx(value, rel=0, abs=1e-14)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-14)
    assert abs((actual * y).sum()) < 1e-14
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


def test_perfect_fit_and_one_sided_slopes():
    x = np.random.default_rng(42).standard_normal((8, 2))
    runner = runner_for(x)
    points = torch.tensor(x, requires_grad=True)
    loss = runner.loss(points)
    loss.backward()
    assert loss.item() == 0 and not points.grad.any()
    final, history = runner.optimize(init=x, steps=3, return_history=True)
    np.testing.assert_array_equal(final, x)
    assert history[KEY] == [0] * 4

    # L1 has opposite one-sided slopes at a perfect fit. Away from the
    # kink the derivative approaches the slope on the corresponding side.
    for h in (1e-6, -1e-6):
        moved = x.copy()
        moved[0, 0] += h
        y = torch.tensor(moved, requires_grad=True)
        runner.loss(y).backward()
        slope = runner.measure(moved)[0][KEY] / h
        assert np.sign(slope) == np.sign(h)
        assert y.grad[0, 0].item() == pytest.approx(slope, abs=1e-6)


def test_refinement_preserves_signal_below_float32_mass_resolution():
    x = np.arange(8, dtype=np.float32)[:, None]
    y = x.copy()
    y[0, 0] += 1e-6
    runner = runner_for(x)
    expected = runner.measure(y)[0][KEY]
    assert 0 < expected < 1e-7
    points = torch.tensor(y, requires_grad=True)
    loss = runner.loss(points)
    assert loss.item() == pytest.approx(expected, abs=1e-13, rel=1e-6)
    loss.backward()
    assert points.grad.abs().max() > 0


def test_partial_equality_and_tied_diameters():
    # A row permutation leaves three of five individual shares unchanged.
    x = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [0.2, 0.3]])
    y = x[[1, 0, 2, 3, 4]]
    runner = runner_for(x)
    points = torch.tensor(y, requires_grad=True)
    loss = runner.loss(points)
    loss.backward()
    p = masses(x)
    assert np.count_nonzero(p == masses(y)) == 3
    value, expected = density_reference(p, y, l1=True)
    assert loss.item() == pytest.approx(value, abs=1e-14)
    np.testing.assert_allclose(points.grad.numpy(), expected, rtol=0, atol=1e-14)
    # A smooth L1 branch with two maximum pairs exercises equal sharing.
    orig = np.arange(5.0)[:, None] ** 2
    tied = torch.tensor(x, requires_grad=True)
    runner_for(orig).loss(tied).backward()
    _, expected = density_reference(masses(orig), x, l1=True)
    np.testing.assert_allclose(tied.grad.numpy(), expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_extreme_units(scale):
    x = np.arange(4.0)[:, None]
    y = torch.tensor(
        [[0.0], [1.0], [4.0], [5.0]], dtype=torch.float64, requires_grad=True
    )
    loss = runner_for(x).loss(y)
    loss.backward()
    moved = (y.detach() * scale).requires_grad_()
    other = runner_for(x / scale).loss(moved)
    other.backward()
    torch.testing.assert_close(other, loss, atol=1e-14, rtol=0)
    torch.testing.assert_close(moved.grad * scale, y.grad, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_with_duplicates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runner = runner_for(np.arange(4.0)[:, None])
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    y = points @ weight
    loss = runner.loss(y)
    assert loss.device == y.device and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().cpu().numpy())[0][KEY], abs=1e-6
    )
    loss.backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0


def test_cache_first_inference_geodesic_and_history():
    x = np.array([[0, 0], [0.1, 0], [0.4, 0.1], [0.3, 0.5]])
    runner = runner_for(x, geodesic=True)
    with torch.inference_mode():
        runner.loss(torch.tensor(x))
    target = runner._density_target
    y = torch.tensor(x, requires_grad=True)
    for moved in (y, y**2, y.flip(1) + 2):
        loss = runner.loss(moved)
        assert runner._density_target is target and not target.requires_grad
        assert loss.item() == pytest.approx(
            runner.measure(moved.detach().numpy())[0][KEY], abs=1e-14, rel=0
        )
        loss.backward()
    restored = pickle.loads(pickle.dumps(runner))
    assert not hasattr(restored, "_density_target")
    torch.testing.assert_close(restored.loss(y), runner.loss(y))
    final, h = runner.optimize(init=x, steps=20, lr=0.005, return_history=True)
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 21
    assert h["loss"] == h[KEY]
    assert h[KEY][0] == pytest.approx(runner.measure(x)[0][KEY])
    assert h[KEY][-1] == pytest.approx(runner.measure(final)[0][KEY])


def test_chazal_and_collapse():
    x = np.arange(5.0)[:, None]
    runner = ZADU([make_spec("dtm", method="chazal", mass=0.5)], x)
    assert runner.measure(x)[0][KEY] == 0
    with pytest.raises(NotImplementedError, match="topoae"):
        runner.loss(torch.tensor(x))
    with pytest.raises(NotImplementedError, match="topoae"):
        runner.optimize()
    with pytest.raises(ValueError, match="collapsed"):
        runner_for(x).loss(torch.zeros((5, 1)))
