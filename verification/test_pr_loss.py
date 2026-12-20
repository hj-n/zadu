"""Signed Pearson loss, numerical refinement and coordinate gradients."""

import math
from itertools import combinations

import numpy as np
import pytest

from zadu import ZADU

from .checks import DATA, read
from .lean_pr import recorded_targets

torch = pytest.importorskip("torch")
SPEC = [{"id": "pr"}]


@pytest.fixture(scope="module")
def targets():
    return recorded_targets()


@pytest.mark.parametrize("case", read("fixtures/pr.json"), ids=lambda c: c["id"])
def test_scoring_fixtures(case, targets):
    data = DATA[case["dataset"]]
    runner = ZADU(SPEC, data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    score = runner.measure(y.detach().numpy())[0]["pearson_r"]
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert 1 - loss.item() == pytest.approx(score, abs=1e-12)
    assert 1 - loss.item() == pytest.approx(case["expected"]["pearson_r"], abs=1e-12)
    if "gap" in case:
        lo, hi = targets[case["id"]]
        assert lo == hi
        assert loss.item() == pytest.approx(float(1 - lo), abs=1e-15)
    loss.backward()
    assert torch.isfinite(y.grad).all()


def test_formula_and_numerical_gradients():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 2))
    runner = ZADU(SPEC, x)
    points = torch.tensor(y, requires_grad=True)
    assert torch.autograd.gradcheck(runner.loss, (points,), atol=1e-8, rtol=1e-6)
    assert torch.autograd.gradgradcheck(runner.loss, (points,))
    runner.loss(points).backward()
    pairs = list(combinations(range(len(x)), 2))
    u = np.array([math.dist(x[i], x[j]) for i, j in pairs])
    v = np.array([math.dist(y[i], y[j]) for i, j in pairs])
    a, b = u - u.mean(), v - v.mean()
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    r = (a @ b) / norms
    derivative = r * b / (b @ b) - a / norms
    expected = np.zeros_like(y)
    for k, (i, j) in enumerate(pairs):
        g = derivative[k] * (y[i] - y[j]) / v[k]
        expected[i] += g
        expected[j] -= g
    actual = points.grad.numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    numerical = np.zeros_like(y)
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-6
        plus = runner.measure(y + h)[0]["pearson_r"]
        minus = runner.measure(y - h)[0]["pearson_r"]
        numerical[index] = (minus - plus) / (2 * h[index])
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-8)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-14)
    assert abs((actual * y).sum()) < 1e-14


def test_small_positive_loss_survives_rounding():
    x = np.arange(4.0)[:, None]
    y = torch.tensor(x)
    y[-1] += 2.0**-30
    loss = ZADU(SPEC, x).loss(y).item()
    assert 0 < loss < 1e-16


@pytest.mark.parametrize("factor", [1e-300, 0.1, 10.0, 1e300])
def test_scale_invariance_and_inverse_gradient(factor):
    x = np.arange(4.0)[:, None]
    y = torch.tensor(
        [[0.0], [1.0], [4.0], [5.0]], dtype=torch.float64, requires_grad=True
    )
    base = ZADU(SPEC, x).loss(y)
    base.backward()
    scaled = (y.detach() * factor).requires_grad_()
    loss = ZADU(SPEC, x / factor).loss(scaled)
    loss.backward()
    torch.testing.assert_close(loss, base, rtol=1e-12, atol=0)
    torch.testing.assert_close(scaled.grad * factor, y.grad, rtol=1e-12, atol=1e-14)


def test_precision_fallback_preserves_derivatives():
    x = np.eye(5)
    x[0, 0] += 2.0**-12
    y = torch.tensor(x[[1, 0, 2, 3, 4]], requires_grad=True)
    runner = ZADU(SPEC, x)
    assert torch.autograd.gradcheck(runner.loss, (y,), eps=1e-8, atol=1e-5, rtol=1e-6)
    # Distinct exact lengths can round to a single float64 value.
    x = np.eye(5)
    x[0, 0] += 2.0**-52
    y = torch.tensor(x[[1, 0, 2, 3, 4]], requires_grad=True)
    narrow = ZADU(SPEC, x).loss(y)
    narrow.backward()
    assert narrow.item() == pytest.approx(1.25, abs=1e-14)
    assert torch.isfinite(y.grad).all() and y.grad.abs().max() > 1e15


def test_score_can_exist_outside_gradient_range():
    x = np.column_stack([np.eye(5), np.zeros(5)])
    x[0, -1] = 1e-200
    y = torch.tensor(x[[1, 0, 2, 3, 4]], requires_grad=True)
    loss = ZADU(SPEC, x).loss(y)
    assert loss.item() == pytest.approx(1.25, abs=1e-14)
    with pytest.raises(FloatingPointError, match="gradient"):
        loss.backward()


def test_invalid_inputs_and_zero_variance():
    x = np.arange(5.0)[:, None]
    with pytest.raises(ValueError, match="3"):
        ZADU(SPEC, x[:2])
    for bad in (np.eye(5), np.zeros((5, 1))):
        with pytest.raises(ValueError, match="undefined"):
            ZADU(SPEC, bad).loss(torch.tensor(x))
        with pytest.raises(ValueError, match="undefined"):
            ZADU(SPEC, x).loss(torch.tensor(bad))
    with pytest.raises(NotImplementedError):
        ZADU([*SPEC, {"id": "stress"}], x).loss(torch.tensor(x))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device_encoder_and_duplicates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.array([[0.0], [0.0], [1.0], [2.0]])
    runner = ZADU(SPEC, x)
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    y = points @ weight
    loss = runner.loss(y)
    assert loss.device == y.device
    assert loss.item() == pytest.approx(
        1 - runner.measure(y.detach().cpu().numpy())[0]["pearson_r"], abs=1e-6
    )
    loss.backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0


def test_geodesic_and_rigid_transforms():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.1, 0.2]])
    runner = ZADU(SPEC, x, geodesic=True)
    y = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 3.0], [1.0, 2.0]], dtype=torch.float64
    )
    score = runner.measure(y.numpy())[0]["pearson_r"]
    for moved in (y, -y.flip(1) + 2):
        assert runner.loss(moved).item() == pytest.approx(1 - score, abs=1e-12)


def test_signed_history_and_refinement():
    x = np.array([[0.0], [1.0], [3.0]])
    runner = ZADU([{"id": "pearson_r"}], x)
    _, hist = runner.optimize(init=x[[0, 2, 1]], steps=1, return_history=True)
    assert hist["loss"][0] == pytest.approx(2.0)
    assert hist["pearson_r"][0] == pytest.approx(-1.0)
    x = np.random.default_rng(7).normal(size=(20, 4))
    runner = ZADU(SPEC, x)
    initial = x[:, :2].copy()
    y, h = runner.optimize(init=initial, steps=20, lr=0.05, return_history=True)
    np.testing.assert_array_equal(initial, x[:, :2])
    assert set(h) == {"loss", "pearson_r"} and len(h["loss"]) == 21
    np.testing.assert_allclose(h["pearson_r"], 1 - np.array(h["loss"]))
    assert h["pearson_r"][0] == pytest.approx(runner.measure(initial)[0]["pearson_r"])
    assert h["pearson_r"][-1] == pytest.approx(runner.measure(y)[0]["pearson_r"])
    assert h["pearson_r"][-1] > h["pearson_r"][0]
