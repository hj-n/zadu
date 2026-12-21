"""Value, first derivative and training checks for the experimental Torch loss."""

import math
import pickle
from contextlib import nullcontext
from itertools import combinations

import numpy as np
import pytest

from zadu import ZADU

from .checks import DATA, read

torch = pytest.importorskip("torch")
SPEC = [{"id": "stress"}]


@pytest.mark.parametrize("case", read("fixtures/stress.json"), ids=lambda c: c["id"])
def test_reference_and_measure(case):
    data = DATA[case["dataset"]]
    runner = ZADU(SPEC, data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    score = runner.measure(y.detach().numpy())[0]["stress"]
    collapsed = bool((y == y[0]).all())
    warning = (
        pytest.warns(RuntimeWarning, match="coincide") if collapsed else nullcontext()
    )
    with warning:
        loss = runner.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert math.sqrt(loss.item()) == pytest.approx(
        case["expected"]["stress"], abs=1e-12
    )
    assert loss.item() == pytest.approx(score**2, rel=1e-12, abs=1e-24)
    loss.backward()
    assert torch.isfinite(y.grad).all()
    if collapsed or score == 0:
        assert torch.count_nonzero(y.grad) == 0


def test_gradient_against_formula_and_finite_differences():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 2))
    runner = ZADU(SPEC, x)
    points = torch.tensor(y, requires_grad=True)
    assert torch.autograd.gradcheck(runner.loss, (points,), atol=1e-8, rtol=1e-6)
    runner.loss(points).backward()
    expected = np.zeros_like(y)
    denominator = 0.0
    for i, j in combinations(range(len(x)), 2):
        u, v = math.dist(x[i], x[j]), math.dist(y[i], y[j])
        denominator += u**2
        derivative = 2 * (v - u) * (y[i] - y[j]) / v
        expected[i] += derivative
        expected[j] -= derivative
    np.testing.assert_allclose(points.grad.numpy(), expected / denominator, atol=1e-14)
    np.testing.assert_array_equal(points.detach().numpy(), y)


def test_coincident_pair_one_sided_derivatives_and_zero_choice():
    runner = ZADU(SPEC, [[0], [2]])
    y = torch.zeros(2, 1, dtype=torch.float64, requires_grad=True)
    with pytest.warns(RuntimeWarning, match="coincide"):
        loss = runner.loss(y)
    loss.backward()
    assert loss.item() == 1 and not y.grad.any()
    for h in (1e-7, -1e-7):
        slope = (runner.loss(y + y.new_tensor([[0], [h]])) - loss) / h
        assert slope.item() == pytest.approx(-np.sign(h), abs=1e-7)
    # A smooth duplicate pair in X and Y, with a third distinct point.
    runner = ZADU(SPEC, [[0], [0], [2]])
    y = torch.tensor([[0.0], [0.0], [3.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(runner.loss, (y,))


@pytest.mark.parametrize("unit", [1e-300, 1e-200, 1.0, 1e200, 1e300])
def test_scale_and_gradient_units(unit):
    x = np.arange(3.0)[:, None] * unit
    y = torch.tensor(
        [[0.0], [unit], [3 * unit]], dtype=torch.float64, requires_grad=True
    )
    loss = ZADU(SPEC, x).loss(y)
    assert loss.item() == pytest.approx(1 / 3)
    loss.backward()
    np.testing.assert_allclose(y.grad.numpy().ravel() * unit, [-1 / 3, -1 / 3, 2 / 3])


def test_small_nonzero_pair_and_constant_feature():
    runner = ZADU(SPEC, [[0], [1]])
    y = torch.tensor([[0.0], [1e-200]], dtype=torch.float64, requires_grad=True)
    runner.loss(y).backward()
    np.testing.assert_allclose(y.grad.numpy().ravel(), [2, -2])
    runner = ZADU(SPEC, [[0], [1e-250]])
    y = torch.tensor([[1e300, 0.0], [1e300, 2e-250]], dtype=torch.float64)
    assert runner.loss(y).item() == 1


def test_rigid_moves_and_geodesic_input():
    x = np.array([[0, 0], [0, np.pi / 4], [np.pi / 3, 0]])
    runner = ZADU(SPEC, x, geodesic=True)
    y = torch.tensor([[0, 0], [1, 0], [1, 2]], dtype=torch.float64)
    score = runner.measure(y.numpy())[0]["stress"]
    for moved in (y, y.flip(1) + 3, -y, y @ y.new_tensor([[0, 1], [-1, 0]])):
        assert runner.loss(moved).item() == pytest.approx(score**2, rel=1e-12)


def test_reuse_only_fixed_data_and_train_encoder():
    x = np.array([[0.0], [1.0], [3.0]])
    runner = ZADU(SPEC, x)
    data = torch.tensor(x)
    x.fill(0)
    with torch.inference_mode():
        runner.loss(data)
    cached = runner._pair_target
    assert not cached.lengths.requires_grad
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    torch.nn.init.constant_(model.weight, 0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    for expected in [0.25, 0.0625, 0.015625]:
        optimizer.zero_grad()
        y = model(data)
        loss = runner.loss(y)
        assert runner._pair_target is cached
        assert loss.item() == pytest.approx(expected)
        loss.backward()
        optimizer.step()
    assert runner.last_run_info is None and runner.emb is None
    restored = pickle.loads(pickle.dumps(runner))
    assert not hasattr(restored, "_pair_target")
    assert restored.loss(data).item() == 0
    assert runner.loss(data.float()).dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_float32_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    runner = ZADU(SPEC, [[0], [2]])
    y = torch.tensor([[0.0], [1.0]], device=device, requires_grad=True)
    loss = runner.loss(y)
    assert loss.device == y.device and loss.item() == 0.25
    loss.backward()
    torch.testing.assert_close(y.grad, y.new_tensor([[0.5], [-0.5]]))


def test_invalid_or_unsupported_inputs():
    y = torch.arange(3, dtype=torch.float64)[:, None]
    runner = ZADU(SPEC, y.numpy())
    for bad in (y.long(), y.half(), y.numpy()):
        with pytest.raises(TypeError, match="PyTorch"):
            runner.loss(bad)
    for bad in (y.ravel(), y[:2], y[:, :0], y * torch.nan, y * torch.inf):
        with pytest.raises(ValueError, match="emb"):
            runner.loss(bad)
    with pytest.raises(ValueError, match="undefined"):
        ZADU(SPEC, np.zeros((3, 1))).loss(y)
    with pytest.raises(ValueError, match="finite range"):
        runner.loss(y * 1e200)
    for specs in (
        [{"id": "topo", "params": {"k": 1}}],
        SPEC * 2,
        [*SPEC, {"id": "pr"}],
    ):
        with pytest.raises(NotImplementedError, match="one 'stress'"):
            ZADU(specs, y.numpy()).loss(y)
    with pytest.raises(NotImplementedError, match="memory budget"):
        ZADU(SPEC, y.numpy(), max_memory_bytes=8192).loss(y)


def test_finite_loss_despite_overflowing_unnormalized_error():
    x = np.arange(4.0)[:, None]
    y = torch.tensor(x * 1e154, requires_grad=True)
    runner = ZADU(SPEC, x)
    loss = runner.loss(y)
    assert loss.item() == pytest.approx(1e308, rel=1e-14)
    loss.backward()
    np.testing.assert_allclose(y.grad.numpy().ravel() / 1e154, [-0.6, -0.2, 0.2, 0.6])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_matching_lengths(dtype):
    info = torch.finfo(dtype)
    for unit in (info.tiny * info.eps, info.max):
        y = torch.tensor([[-unit], [0.0], [unit]], dtype=dtype, requires_grad=True)
        loss = ZADU(SPEC, y.detach().numpy()).loss(y)
        assert loss.item() == 0
        loss.backward()
        assert not y.grad.any()


def test_refine_coordinates_and_rescore():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 4))
    runner = ZADU(SPEC, x)
    initial = x[:, :2].copy()
    y = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.Adam([y], lr=0.05)
    before = runner.measure(initial)[0]["stress"]
    expected = [before]
    for _ in range(20):
        optimizer.zero_grad()
        runner.loss(y).backward()
        optimizer.step()
        expected.append(runner.measure(y.detach().numpy())[0]["stress"])
    after = expected[-1]
    result, history = runner.optimize(
        init=initial, steps=20, lr=0.05, return_history=True
    )
    np.testing.assert_array_equal(initial, x[:, :2])
    np.testing.assert_allclose(result, y.detach().numpy(), atol=1e-14)
    np.testing.assert_allclose(history["stress"], expected, atol=1e-14)
    np.testing.assert_allclose(history["loss"], np.square(expected), atol=1e-14)
    assert after < before
    assert runner.loss(y).item() == pytest.approx(after**2, rel=1e-12)


def test_optimize_pca_and_owned_input():
    from sklearn.decomposition import PCA

    x = np.random.default_rng(42).standard_normal((12, 4))
    runner = ZADU(SPEC, x)
    initial = PCA(n_components=2, svd_solver="full").fit_transform(x)
    initial.setflags(write=False)
    direct = runner.optimize(initial, steps=5)
    assert direct.shape == (12, 2) and direct.dtype == np.float64
    assert not np.shares_memory(initial, direct)
    np.testing.assert_allclose(direct, runner.optimize(steps=5))
    tensor = torch.tensor(initial, requires_grad=True)
    with torch.inference_mode():
        updated = runner.optimize(tensor, steps=5)
    np.testing.assert_array_equal(tensor.detach().numpy(), initial)
    assert tensor.grad is None
    np.testing.assert_allclose(updated, direct)
    assert runner.last_run_info is None
    assert runner.optimize(initial[:, ::-1], steps=1).shape == (12, 2)


def test_optimize_seed_and_history():
    runner = ZADU(SPEC, np.arange(8)[:, None])
    y, history = runner.optimize(
        "random", steps=2, n_components=3, random_state=5, return_history=True
    )
    assert y.shape == (8, 3) and len(history["loss"]) == 3
    np.testing.assert_array_equal(
        y, runner.optimize("random", steps=2, n_components=3, random_state=5)
    )
    assert not np.array_equal(
        y, runner.optimize("random", steps=2, n_components=3, random_state=6)
    )
    assert runner.optimize(y, steps=1).shape == y.shape
    assert runner.optimize("pca", n_components=1, steps=1).shape == (8, 1)


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"steps": 0}, ValueError),
        ({"steps": 1.5}, TypeError),
        ({"steps": True}, TypeError),
        ({"lr": -1}, ValueError),
        ({"lr": np.inf}, ValueError),
        ({"lr": np.nan}, ValueError),
        ({"return_history": "yes"}, TypeError),
        ({"random_state": -1}, ValueError),
        ({"random_state": True}, TypeError),
        ({"n_components": 0}, ValueError),
        ({"n_components": 3}, ValueError),
        ({"init": "tsne"}, ValueError),
        ({"init": np.zeros((4, 2))}, ValueError),
        ({"init": np.arange(6).reshape(3, 2)}, ValueError),
        ({"init": np.full((4, 2), np.nan)}, ValueError),
        ({"init": np.arange(4)[:, None], "n_components": 2}, ValueError),
        ({"init": np.arange(4)[:, None] * 1j}, TypeError),
    ],
)
def test_optimize_rejects_bad_options(kwargs, exc):
    with pytest.raises(exc):
        ZADU(SPEC, np.arange(8).reshape(4, 2)).optimize(**kwargs)


def test_optimize_unsupported_runner():
    x = np.arange(8).reshape(4, 2)
    with pytest.raises(NotImplementedError, match="optimize"):
        ZADU([*SPEC, {"id": "pr"}], x).optimize()
    with pytest.raises(NotImplementedError, match="memory budget"):
        ZADU(SPEC, x, max_memory_bytes=8192).optimize()
    with pytest.raises(ValueError, match="undefined"):
        ZADU(SPEC, x * 0).optimize()
