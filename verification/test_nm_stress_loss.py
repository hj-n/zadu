"""Kruskal Stress-1 squared, independent fits and first-order derivatives."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec

from .checks import DATA, read
from .nm_stress_reference import reference
from .reference.pairs import pairs

torch = pytest.importorskip("torch")
KEY = "non_metric_stress"
POLICIES = ["secondary", "primary"]


def runner(x, ties="secondary", **kwargs):
    return ZADU([make_spec("nm_stress", ties=ties)], x, **kwargs)


@pytest.mark.parametrize("case", read("fixtures/nm_stress.json"), ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    d = DATA[case["dataset"]]
    r = runner(d["original"], **case["params"])
    y = torch.tensor(d["projection"], dtype=torch.float64, requires_grad=True)
    loss = r.loss(y)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.sqrt().item() == pytest.approx(
        case["expected"][KEY], abs=1e-14, rel=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("ties", POLICIES)
@pytest.mark.parametrize("n", [5, 12, 100])
def test_fit_derivative_and_reordering(ties, n):
    # The long tied groups exercise the indexed sort, shorter ones insertion.
    x = np.arange(n, dtype=float)[:, None]
    r = runner(x, ties)
    rng = np.random.default_rng(42)
    order = r._resource_cache.original_pair_order()
    ids = order.indices.copy()
    for _ in range(2):
        y = rng.normal(size=(n, 2))
        value, g = reference(x, y, ties)
        t = torch.tensor(y, requires_grad=True)
        loss = r.loss(t)
        loss.backward()
        assert loss.item() == pytest.approx(value, abs=1e-14, rel=0)
        np.testing.assert_allclose(t.grad, g, atol=1e-13, rtol=0)
        np.testing.assert_allclose(t.grad.sum(0), 0, atol=1e-13)
        assert abs(float((t.grad * t.detach()).sum())) < 1e-13
        assert order is r._resource_cache.original_pair_order()
        np.testing.assert_array_equal(order.indices, ids)
        if n == 5:
            exhaustive = pairs("nm_stress", x, y, ties=ties)[0][KEY]
            assert loss.item() == pytest.approx(exhaustive**2, abs=1e-14)
            assert torch.autograd.gradcheck(r.loss, (t,))
            for index in np.ndindex(y.shape):
                h = np.zeros_like(y)
                h[index] = 1e-6
                hi, lo = [r.measure(y + sign * h)[0][KEY] ** 2 for sign in (1, -1)]
                assert t.grad[index].item() == pytest.approx((hi - lo) / 2e-6, abs=1e-9)


def test_ties_and_denominator():
    x = np.arange(3.0)[:, None]
    y = torch.tensor([[0.0], [1.0], [3.0]], dtype=torch.float64, requires_grad=True)
    loss = runner(x).loss(y)
    assert loss.item() == pytest.approx(1 / 28)
    loss.backward()
    np.testing.assert_allclose(
        y.grad[:, 0], np.array([18, -27, 9]) / 196, atol=1e-15, rtol=0
    )
    assert runner(x, "primary").loss(y).item() == 0
    x[-1, 0] = np.nextafter(2.0, 3.0)
    assert runner(x).loss(y).item() == 0


@pytest.mark.parametrize("ties", POLICIES)
def test_equal_projection_lengths_and_coincidences(ties):
    x = np.array([0.0, 0.0, 1.0, 2.0, 2.0])[:, None]
    r = runner(x, ties)
    for y in (
        np.array([0.0, 1.0, 2.0, 4.0, 3.0])[:, None],
        np.array([0.0, 0.0, 1.0, 0.0, 3.0])[:, None],
    ):
        t = torch.tensor(y, requires_grad=True)
        loss = r.loss(t)
        loss.backward()
        value, g = reference(x, y, ties)
        assert loss.item() == pytest.approx(value, abs=1e-14)
        np.testing.assert_allclose(t.grad, g, atol=1e-14)


@pytest.mark.parametrize("ties", POLICIES)
def test_boundary_of_pooling(ties):
    x = np.array([0.0, 1.0, 3.0])[:, None]
    t = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64, requires_grad=True)
    r = runner(x, ties)
    loss = r.loss(t)
    loss.backward()
    assert loss.item() == 0 and not t.grad.any()
    assert r.loss(t.detach() + t.new_tensor([[0.0], [1e-5], [0.0]])).item() > 0
    assert r.loss(t.detach() - t.new_tensor([[0.0], [1e-5], [0.0]])).item() == 0


def test_stretched_grid():
    x = np.indices((12, 12)).reshape(2, -1).T.astype(float)
    y = x * [1.002, 1.0]
    r = runner(x, "primary")
    assert runner(x).loss(torch.tensor(y)).item() > 0
    final, h = r.optimize(init=y, steps=4, return_history=True)
    np.testing.assert_array_equal(y, final)
    assert h["loss"] == [0.0] * 5


@pytest.mark.parametrize("ties", POLICIES)
@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_extreme_units(ties, scale):
    x = np.arange(5.0)[:, None]
    y = np.array([0.0, 4.0, 2.0, 6.0, 1.0])[:, None]
    z = np.column_stack([y * scale, np.full(len(x), 1e300)])
    t = torch.tensor(z, requires_grad=True)
    loss = runner(x / scale, ties).loss(t)
    value, g = reference(x, y, ties)
    loss.backward()
    assert loss.item() == pytest.approx(value, abs=1e-14)
    np.testing.assert_allclose(t.grad[:, :1] * scale, g, atol=1e-13)
    assert not t.grad[:, 1].any()


def test_short_distances():
    x = np.array([0.0, 1e-250, 3e-250, 1.0])[:, None]
    y = torch.tensor([[0.0], [1.0], [3.0], [10.0]], dtype=torch.float64)
    assert runner(x).loss(y).item() == pytest.approx(7 / 366)
    assert runner(x, "primary").loss(y).item() == 0
    t = torch.tensor(x, requires_grad=True)
    loss = runner(x).loss(t)
    loss.backward()
    assert loss.item() == 0 and not t.grad.any()


@pytest.mark.parametrize("ties", POLICIES)
def test_optimization_and_history(ties):
    x = np.arange(10.0)[:, None]
    y = np.random.default_rng(42).standard_normal((10, 2))
    t = torch.tensor(y, requires_grad=True)
    r = runner(x, ties)
    with torch.inference_mode():
        r.loss(t)
    final, h = r.optimize(init=t, steps=30, return_history=True)
    np.testing.assert_array_equal(t.detach(), y)
    assert len(h["loss"]) == 31 and h[KEY][-1] < h[KEY][0]
    np.testing.assert_array_equal(np.sqrt(h["loss"]), h[KEY])
    for index, z in [(0, y), (-1, final)]:
        assert h[KEY][index] == pytest.approx(r.measure(z)[0][KEY], abs=1e-14)
    other = pickle.loads(pickle.dumps(r))
    torch.testing.assert_close(other.loss(t), r.loss(t))


def test_invalid_and_constant():
    x = np.arange(5.0)[:, None]
    y = torch.tensor(x)
    for a, b in [(0 * x, y), (x, 0 * y)]:
        with pytest.raises(ValueError, match="undefined"):
            runner(a).loss(b)
    with pytest.raises(ValueError, match="label"):
        runner(x).loss(y, label=[1] * len(x))
    external = ExecutionConfig(pair_order_strategy="external", temporary_budget="2MiB")
    r = runner(x, execution=external)
    with pytest.raises(NotImplementedError, match="in-memory"):
        r.loss(y)
    assert r.measure(x)[0][KEY] == 0
    assert runner(np.eye(5), "primary").loss(y).item() == 0
    assert runner(np.eye(5)).loss(y).item() > 0


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("ties", POLICIES)
def test_device(device, ties):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.arange(16.0)[:, None]
    y = np.random.default_rng(42).standard_normal((16, 2)).astype(np.float32)
    t = torch.tensor(y, device=device, requires_grad=True)
    value, g = reference(x, y.astype(float), ties)
    loss = runner(x, ties).loss(t)
    assert loss.dtype == t.dtype and loss.device == t.device
    assert loss.item() == pytest.approx(value, abs=1e-6)
    loss.backward()
    np.testing.assert_allclose(t.grad.cpu(), g, atol=1e-6, rtol=0)


def test_gradient_outside_tensor_range():
    y = torch.tensor(np.array([0.0, 1.0, 3.0])[:, None] * 1e-310, requires_grad=True)
    loss = runner(np.arange(3.0)[:, None]).loss(y)
    assert loss.item() == pytest.approx(1 / 28)
    with pytest.raises(FloatingPointError, match="gradient"):
        loss.backward()
