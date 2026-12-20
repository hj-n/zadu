"""Chazal mass integration, nonsmooth points and coordinate optimization."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .chazal_reference import profile, reference
from .checks import DATA, read

torch = pytest.importorskip("torch")
KEY = "distance_to_measure"
CASES = [c for c in read("fixtures/dtm.json") if c["params"].get("method") == "chazal"]


def runner_for(x, mass, **kwargs):
    return ZADU([make_spec("dtm", method="chazal", mass=mass)], x, **kwargs)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    runner = runner_for(data["original"], case["params"]["mass"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(case["expected"][KEY], rel=0, abs=1e-14)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], rel=0, abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()
    if case["id"] == "tetrahedron_two":
        assert loss.item() == pytest.approx(np.sqrt(0.5))
        assert not y.grad.any()


@pytest.mark.parametrize("mass", [0.18, 0.25, 0.45, 0.99])
def test_smooth_branches(mass):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    runner = runner_for(x, mass)
    points = torch.tensor(y, requires_grad=True)
    loss = runner.loss(points)
    loss.backward()
    actual = points.grad.numpy()
    value, expected = reference(profile(x, mass), y, mass)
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
        numerical[index] = (
            runner.measure(y + h)[0][KEY] - runner.measure(y - h)[0][KEY]
        ) / 2e-5
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-9)


@pytest.mark.parametrize("mass", [0.4, 0.5, 0.6])
def test_equal_shares_at_both_boundaries(mass):
    # Four nearest neighbors tied at the center, two tied diameter pairs.
    x = np.array([0.0, 1.0, 4.0, 9.0, 16.0])[:, None]
    y = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    value, expected = reference(profile(x, mass), y, mass)
    for order in [np.arange(5), [3, 0, 1, 4, 2]]:
        t = torch.tensor(y[order], requires_grad=True)
        loss = runner_for(x[order], mass).loss(t)
        loss.backward()
        assert loss.item() == pytest.approx(value, abs=1e-14)
        np.testing.assert_allclose(t.grad.numpy(), expected[order], rtol=0, atol=1e-14)


def test_decimal_cutoff():
    # A spurious fraction of the eighth atom would produce a nonzero radius.
    x = np.concatenate((np.zeros(7), np.ones(93)))[:, None]
    t = torch.tensor(x, requires_grad=True)
    r = runner_for(x, 0.07)
    loss = r.loss(t)
    loss.backward()
    assert loss.item() == 0 and not t.grad.any()


def test_perfect_fit_and_one_sided_slopes():
    x = np.random.default_rng(42).standard_normal((12, 2))
    r = runner_for(x, 0.44)
    t = torch.tensor(x, requires_grad=True)
    loss = r.loss(t)
    loss.backward()
    assert loss.item() == 0 and not t.grad.any()
    final, h = r.optimize(init=x, steps=3, return_history=True)
    np.testing.assert_array_equal(final, x)
    assert h[KEY] == [0] * 4
    for step in (1e-6, -1e-6):
        moved = x.copy()
        moved[0, 0] += step
        y = torch.tensor(moved, requires_grad=True)
        r.loss(y).backward()
        slope = r.measure(moved)[0][KEY] / step
        assert np.sign(slope) == np.sign(step)
        assert y.grad[0, 0].item() == pytest.approx(slope, abs=1e-6)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_units_and_collapse(scale):
    x = np.arange(4.0)[:, None]
    y = torch.tensor(
        [[0.0], [1.0], [4.0], [5.0]], dtype=torch.float64, requires_grad=True
    )
    r = runner_for(x, 0.65)
    loss = r.loss(y)
    loss.backward()
    moved = (y.detach() * scale).requires_grad_()
    other = runner_for(x / scale, 0.65).loss(moved)
    other.backward()
    torch.testing.assert_close(other, loss, atol=1e-14, rtol=0)
    torch.testing.assert_close(moved.grad * scale, y.grad, atol=1e-14, rtol=1e-12)
    with pytest.raises(ValueError, match="collapsed"):
        r.loss(torch.zeros_like(y))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_with_duplicates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.arange(5.0)[:, None]
    r = runner_for(x, 0.36)
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [1.0, 3.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    y = points @ weight
    loss = r.loss(y)
    assert loss.device == y.device and loss.dtype == y.dtype
    value, expected = reference(profile(x, 0.36), points.cpu().numpy(), 0.36)
    assert loss.item() == pytest.approx(value, abs=1e-6)
    loss.backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0
    np.testing.assert_allclose(
        weight.grad.cpu().numpy(), points.cpu().numpy().T @ expected, atol=1e-6
    )


def test_cache_first_inference_geodesic_and_history():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.4, 0.1], [0.3, 0.5]])
    r = runner_for(x, 0.55, geodesic=True)
    with torch.inference_mode():
        r.loss(torch.tensor(x))
    target = r._chazal_target
    y = torch.tensor(x, requires_grad=True)
    for moved in (y, y**2, y.flip(0) + 2):
        loss = r.loss(moved)
        assert r._chazal_target is target and not target.requires_grad
        assert loss.item() == pytest.approx(
            r.measure(moved.detach().numpy())[0][KEY], abs=1e-14, rel=0
        )
        loss.backward()
    restored = pickle.loads(pickle.dumps(r))
    assert not hasattr(restored, "_chazal_target")
    torch.testing.assert_close(restored.loss(y), r.loss(y))
    final, h = r.optimize(init=x, steps=20, lr=0.005, return_history=True)
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 21
    assert h["loss"] == h[KEY]
    assert h[KEY][0] == pytest.approx(r.measure(x)[0][KEY])
    assert h[KEY][-1] == pytest.approx(r.measure(final)[0][KEY])


def test_short_neighborhoods_alongside_unit_diameter():
    # The first pair has positive distance, but its square rounds to zero.
    x = np.array([0.0, 0.0, 1.0, 1.0])[:, None]
    y = torch.tensor(
        [[0.0], [1e-250], [1.0], [1.0]], dtype=torch.float64, requires_grad=True
    )
    r = runner_for(x, 0.5)
    loss = r.loss(y)
    assert loss.item() == pytest.approx(1e-250 / np.sqrt(8), abs=0, rel=1e-14)
    assert loss.item() == pytest.approx(
        r.measure(y.detach().numpy())[0][KEY], abs=0, rel=1e-14
    )
    loss.backward()
    assert y.grad[1, 0].item() == pytest.approx(1 / np.sqrt(8))
    assert torch.isfinite(y.grad).all()
