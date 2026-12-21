"""Differentiable TopoAE density KL, Moor et al. (2020), section 5.1.3."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .density_reference import density_reference, masses

torch = pytest.importorskip("torch")
KEY = "kl_divergence"
CASES = [
    c
    for c in read("fixtures/kl_div.json")
    if c["params"].get("method", "density") == "density"
]


def runner_for(x, **kwargs):
    return ZADU([make_spec("kl_div")], x, **kwargs)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    runner = ZADU([make_spec("kl_div", **case["params"])], data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(case["expected"][KEY], rel=0, abs=1e-14)
    if case["id"] == "kl_cancellation":
        assert loss.item() == pytest.approx(case["expected"][KEY], rel=1e-6, abs=0)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], rel=0, abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("sigma", [0.01, 0.1, 1.0])
def test_formula_and_numerical_gradients(sigma):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    runner = ZADU([make_spec("kl_div", method="density", sigma=sigma)], x)
    points = torch.tensor(y, requires_grad=True)
    value, expected = density_reference(masses(x, sigma), y, sigma)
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


def test_perfect_density_can_reverse_every_nearest_neighbor():
    # The right-hand vertices swap. All four distance multisets stay equal.
    x = np.array([[0, 0], [1, 0], [1, 2], [0, 2.0]])
    y = x[[0, 2, 1, 3]]
    runner = ZADU([make_spec("kl_div"), make_spec("dtm"), make_spec("tnc", k=1)], x)
    kl, dtm, tnc = runner.measure(y)
    assert kl[KEY] == dtm["distance_to_measure"] == 0
    assert tnc["trustworthiness"] == tnc["continuity"] == 0
    resources = [r for r in runner.last_run_info["resources"] if r["kind"] == "density"]
    assert len(resources) == 2 and all(r["consumer_count"] == 2 for r in resources)
    points = torch.tensor(y, requires_grad=True)
    loss = runner_for(x).loss(points)
    loss.backward()
    assert loss.item() == 0 and not points.grad.any()


def test_density_roundoff_refinement_preserves_small_nonzero_changes():
    x = np.array([[0, 0], [1, 0], [1, 2], [0, 2.0]])
    y = x[[0, 2, 1, 3]]
    y[0, 0] += 1e-14
    runner = runner_for(x)
    expected = runner.measure(y)[0][KEY]
    assert 0 < expected < 1e-28
    points = torch.tensor(y, requires_grad=True)
    loss = runner.loss(points)
    loss.backward()
    assert loss.item() == pytest.approx(expected, rel=1e-12, abs=0)
    assert torch.isfinite(points.grad).all() and points.grad.any()


def test_equal_diameter_pairs_share_gradient():
    # Two equal diagonals and an off-center interior point. The diameter
    # derivative is nonzero, so selecting only the first maximum would fail.
    x = np.arange(5.0)[:, None] ** 2
    y = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [0.2, 0.3]])
    runner = runner_for(x)
    points = torch.tensor(y, requires_grad=True)
    runner.loss(points).backward()
    _, expected = density_reference(masses(x), y)
    np.testing.assert_allclose(points.grad.numpy(), expected, rtol=0, atol=1e-14)
    perm = [1, 2, 3, 4, 0]
    moved = torch.tensor(y[perm], requires_grad=True)
    runner_for(x[perm]).loss(moved).backward()
    torch.testing.assert_close(moved.grad, points.grad[perm])


@pytest.mark.parametrize("scale", [1e-300, 1e-100, 1e100, 1e300])
def test_extreme_units_and_constant_feature(scale):
    x = np.arange(4.0)[:, None]
    y = torch.tensor(
        [[0.0], [1.0], [4.0], [5.0]], dtype=torch.float64, requires_grad=True
    )
    ref = runner_for(x).loss(y)
    ref.backward()
    varied = torch.tensor(
        np.column_stack([y.detach().numpy() * scale, np.full(4, 1e300)]),
        requires_grad=True,
    )
    loss = runner_for(x / scale).loss(varied)
    loss.backward()
    torch.testing.assert_close(loss, ref, rtol=1e-12, atol=0)
    torch.testing.assert_close(
        varied.grad[:, :1] * scale, y.grad, rtol=1e-12, atol=1e-14
    )
    assert not varied.grad[:, 1].any()


def test_subnormal_bandwidth_and_zero_diameters():
    x = np.arange(4.0)[:, None]
    sigma = 1e-320
    runner = ZADU([make_spec("kl_div", sigma=sigma)], x)
    y = torch.tensor(
        [[0.0], [np.sqrt(sigma)], [0.5], [1.0]], dtype=torch.float64, requires_grad=True
    )
    loss = runner.loss(y)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy())[0][KEY], abs=1e-14, rel=0
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()
    with pytest.raises(ValueError, match="float64"):
        runner.loss(y.float())
    with pytest.raises(ValueError, match=r"diameter|distances are zero"):
        runner_for(np.zeros_like(x))
    with pytest.raises(ValueError, match="collapsed"):
        runner_for(x).loss(torch.zeros_like(y))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_with_coincident_points(device):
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
    assert (
        runner.loss(
            torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64)
        ).dtype
        == torch.float64
    )


def test_geodesic_cache_and_inference_first():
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


def test_history_and_refinement():
    x = np.random.default_rng(42).normal(size=(40, 4))
    runner = runner_for(x)
    initial = x[:, :2].copy()
    final, h = runner.optimize(init=initial, steps=20, return_history=True)
    np.testing.assert_array_equal(initial, x[:, :2])
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 21
    assert h["loss"] == h[KEY]
    assert h[KEY][0] == pytest.approx(runner.measure(initial)[0][KEY])
    assert h[KEY][-1] == pytest.approx(runner.measure(final)[0][KEY])
    assert h[KEY][-1] < h[KEY][0]


def test_float32_close_masses():
    x = np.random.default_rng(42).standard_normal((300, 2))
    runner = runner_for(x)
    y = torch.tensor(
        x + 0.001 * np.random.default_rng(7).standard_normal(x.shape),
        dtype=torch.float32,
    )
    expected = runner.measure(y.numpy())[0][KEY]
    assert 0 < expected < 1e-7
    assert runner.loss(y).item() == pytest.approx(expected, rel=5e-4, abs=0)
