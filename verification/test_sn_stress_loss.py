"""Value and differentiation checks for the fitted Stress objective."""

import math
from itertools import combinations

import numpy as np
import pytest

from zadu import ZADU

from .checks import DATA, read
from .lean_stress import recorded_targets

torch = pytest.importorskip("torch")
SPEC = [{"id": "sn_stress"}]
KEY = "scale_normalized_stress"


@pytest.fixture(scope="module")
def targets():
    return recorded_targets()


@pytest.mark.parametrize("case", read("fixtures/sn_stress.json"), ids=lambda c: c["id"])
def test_reference_and_fitted_measure(case, targets):
    data = DATA[case["dataset"]]
    runner = ZADU(SPEC, data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    score = runner.measure(y.detach().numpy())[0][KEY]
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert math.sqrt(loss.item()) == pytest.approx(case["expected"][KEY], abs=1e-12)
    assert loss.item() == pytest.approx(score**2, rel=1e-12, abs=1e-24)
    if "spike" in case:
        assert loss.item() == pytest.approx(
            float(targets[case["id"]]["sn_stress"]), abs=1e-14
        )
    if case["id"] == "sn_near":
        assert loss.item() > 0
    loss.backward()
    assert torch.isfinite(y.grad).all()
    if score == 0:
        assert torch.count_nonzero(y.grad) == 0


def test_full_fit_against_envelope_and_finite_differences():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 2))
    runner = ZADU(SPEC, x)
    points = torch.tensor(y, requires_grad=True)
    assert torch.autograd.gradcheck(runner.loss, (points,), atol=1e-8, rtol=1e-6)
    # Detaching the optimum can pass a first-order check but breaks this one.
    assert torch.autograd.gradgradcheck(
        runner.loss,
        (points,),
        grad_outputs=torch.tensor(1.0, dtype=torch.float64, requires_grad=True),
    )
    runner.loss(points).backward()
    pairs = [
        (i, j, math.dist(x[i], x[j]), math.dist(y[i], y[j]))
        for i, j in combinations(range(len(x)), 2)
    ]
    a = sum(u * v for _, _, u, v in pairs) / sum(v**2 for _, _, _, v in pairs)
    denominator = sum(u**2 for _, _, u, _ in pairs)
    expected = np.zeros_like(y)
    for i, j, u, v in pairs:
        gradient = 2 * a * (a * v - u) * (y[i] - y[j]) / (v * denominator)
        expected[i] += gradient
        expected[j] -= gradient
    actual = points.grad.numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-14)
    assert abs((actual * y).sum()) < 1e-14
    numerical = np.zeros_like(y)
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-6
        plus = runner.measure(y + h)[0][KEY]
        minus = runner.measure(y - h)[0][KEY]
        numerical[index] = (plus**2 - minus**2) / (2 * h[index])
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-8)


@pytest.mark.parametrize("factor", [1e-300, 0.1, 1.0, 10.0, 1e300])
def test_value_and_gradient_under_rescaling(factor):
    # The physical fitted scale can overflow, even though the loss is bounded.
    runner = ZADU(SPEC, np.arange(3.0)[:, None] / factor)
    y = torch.tensor(
        [[0.0], [factor], [3 * factor]], dtype=torch.float64, requires_grad=True
    )
    loss = runner.loss(y)
    assert loss.item() == pytest.approx(1 / 28, rel=1e-13)
    loss.backward()
    np.testing.assert_allclose(
        y.grad.numpy().ravel() * factor, np.array([9.0, -13.5, 4.5]) / 98, rtol=1e-12
    )


def test_coincident_points_and_collapse():
    runner = ZADU(SPEC, [[0], [1], [2]])
    y = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64, requires_grad=True)
    loss = runner.loss(y)
    loss.backward()
    assert torch.isfinite(y.grad).all()
    # The coincident pair uses the zero gradient of the norm. Other pairs
    # still contribute, with a different value on each side of the kink.
    h = y.new_tensor([[0.0], [1e-7], [0.0]])
    left = (loss - runner.loss(y - h)).item() / 1e-7
    right = (runner.loss(y + h) - loss).item() / 1e-7
    assert left - right == pytest.approx(1.0, abs=1e-6)
    assert y.grad[1].item() == pytest.approx((left + right) / 2, abs=1e-6)
    with pytest.raises(ValueError, match="collapsed"):
        runner.loss(y * 0)
    with pytest.raises(ValueError, match="coincide"):
        runner.optimize(init=y * 0)
    with pytest.raises(ValueError, match="undefined"):
        ZADU(SPEC, np.zeros((3, 1))).loss(y)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_float32_and_wide_input_units(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runner = ZADU(SPEC, np.arange(3.0)[:, None] * 1e300)
    y = torch.tensor([[0.0], [1.0], [3.0]], device=device, requires_grad=True)
    loss = runner.loss(y)
    assert loss.device == y.device and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(1 / 28, rel=1e-6)
    loss.backward()
    torch.testing.assert_close(y.grad.ravel(), y.new_tensor([9.0, -13.5, 4.5]) / 98)


def test_geodesic_rigid_motion_and_constant_features():
    runner = ZADU(SPEC, [[0, 0], [1, 0], [0, 1]], geodesic=True)
    y = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
    score = runner.measure(y.numpy())[0][KEY]
    for moved in (
        y,
        -y.flip(1) + 2,
        torch.cat([y * 1e-250, y.new_full((3, 1), 1e300)], dim=1),
    ):
        assert runner.loss(moved).item() == pytest.approx(score**2, rel=1e-12)


def test_fit_recomputed_and_optimizer_history():
    x = np.random.default_rng(7).normal(size=(18, 4))
    runner = ZADU([{"id": KEY}], x)
    initial = x[:, :2].copy()
    y, history = runner.optimize(init=initial, steps=20, lr=0.05, return_history=True)
    np.testing.assert_array_equal(initial, x[:, :2])
    assert set(history) == {"loss", KEY}
    assert len(history[KEY]) == 21
    np.testing.assert_allclose(np.square(history[KEY]), history["loss"])
    assert history[KEY][0] == pytest.approx(runner.measure(initial)[0][KEY])
    assert history[KEY][-1] == pytest.approx(runner.measure(y)[0][KEY])
    assert history[KEY][-1] < history[KEY][0]
    with pytest.raises(NotImplementedError):
        ZADU([*SPEC, {"id": "stress"}], x).loss(torch.tensor(initial))
