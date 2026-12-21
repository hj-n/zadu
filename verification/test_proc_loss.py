"""Fixed original neighbors, QR compression and the envelope derivative."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .proc_reference import reference

torch = pytest.importorskip("torch")
KEY = "procrustes"


def runner(x, k):
    return ZADU([make_spec("proc", k=k)], x)


@pytest.mark.parametrize("case", read("fixtures/proc.json"), ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    d = DATA[case["dataset"]]
    r = ZADU([make_spec("proc", **case["params"])], d["original"])
    y = torch.tensor(d["projection"], dtype=torch.float64, requires_grad=True)
    loss = r.loss(y)
    assert loss.ndim == 0
    assert loss.item() == pytest.approx(case["expected"][KEY], abs=1e-12, rel=0)
    loss.backward()
    assert torch.isfinite(y.grad).all()
    if "side" in case:
        assert y.grad.abs().max().item() < 1e-12


@pytest.mark.parametrize(
    "d,e,k", [(5, 1, 3), (3, 2, 6), (15, 2, 5), (12, 4, 3), (11, 5, 2), (4, 4, 8)]
)
def test_envelope_and_qr(d, e, k):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(9, d))
    y = rng.normal(size=(9, e))
    r = runner(x, k)
    t = torch.tensor(y, requires_grad=True)
    loss = r.loss(t)
    loss.backward()
    ids = np.argsort(np.linalg.norm(x[:, None] - x, axis=2), kind="stable")[
        :, 1 : k + 1
    ]
    value, g = reference(x, y, ids)
    np.testing.assert_array_equal(r.orig_knn_indices, ids)
    assert r._proc_target[0].shape == (len(x), k, min(d, k))
    assert loss.item() == pytest.approx(value, abs=1e-13, rel=0)
    np.testing.assert_allclose(t.grad, g, atol=1e-13, rtol=0)
    np.testing.assert_allclose(t.grad.sum(dim=0), 0, atol=1e-13)
    assert torch.autograd.gradcheck(r.loss, (t,))
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-6
        a, b = [r.measure(y + sign * h)[0][KEY] for sign in (1, -1)]
        assert g[index] == pytest.approx((a - b) / 2e-6, abs=1e-8)
    np.testing.assert_allclose(r.loss(3 + t.flip(1)).item(), value, atol=1e-13)


@pytest.mark.parametrize("factor", [0.5, 1.0, 2.0])
def test_repeated_singular_values(factor):
    # The first anchor has a symmetric cross with two equal singular values.
    x = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
    r = runner(x, 4)
    t = torch.tensor(x * factor, requires_grad=True)
    loss = r.loss(t)
    assert loss.item() == pytest.approx((1 - factor) ** 2, abs=1e-14)
    loss.backward()
    assert torch.isfinite(t.grad).all()
    assert (t.grad * torch.tensor(x)).sum().item() == pytest.approx(
        2 * (factor - 1), abs=1e-13
    )


def test_partial_polar_and_collapse():
    x = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
    r = runner(x, 4)
    for factor in ([1.0, 0.0], [0.0, 0.0]):
        y = torch.tensor(x * factor, requires_grad=True)
        loss = r.loss(y)
        loss.backward()
        assert loss.item() == pytest.approx(r.measure(y.detach().numpy())[0][KEY])
        torch.testing.assert_close(
            y.grad[:, 1], torch.zeros_like(y[:, 1]), atol=1e-14, rtol=0
        )
    assert loss.item() == 1
    assert not y.grad.any()
    with pytest.raises(ValueError, match="coincide"):
        r.optimize(init=y, steps=1)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_common_units(scale):
    x = np.array([[0, 0], [1, 1], [0, 2], [4, 2], [1, 4]], float)
    y = torch.tensor(x[:, ::-1].copy() * 2 * scale, requires_grad=True)
    r = runner(x * scale, 3)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == pytest.approx(1, abs=1e-14)
    assert torch.isfinite(y.grad).all()
    assert (y * y.grad).sum().item() == pytest.approx(4, abs=1e-13)


def test_tiny_residual_and_large_offsets():
    x = np.random.default_rng(32).normal(size=(9, 6))
    t = torch.tensor(x * (1 + 1e-9), requires_grad=True)
    assert runner(x, 2).loss(t).item() == pytest.approx(1e-18, rel=2e-6, abs=0)
    x = np.array([0, 1, 3, 4], np.int64)[:, None]
    y = torch.tensor([[4.0], [1.0], [3.0], [0.0]], dtype=torch.float64)
    assert runner(x + 2**62, 2).loss(y).item() == pytest.approx(2 / 9)
    extreme = np.array([-1e308, 1e308, 0.0, 1.0])[:, None]
    t = torch.tensor(extreme, requires_grad=True)
    value = runner(extreme, 3).loss(t)
    assert value.item() < 1e-25
    value.backward()
    assert torch.isfinite(t.grad).all()


def test_resource_reuse_ties_and_serialization():
    x = np.array([0, 1, -1, 2, -2], float)[:, None]
    y = torch.tensor(
        [[2.0], [4.0], [0.0], [9.0], [-7.0]], dtype=torch.float64, requires_grad=True
    )
    r = runner(x, 3)
    with torch.inference_mode():
        r.loss(y)
    original = r._proc_target
    loss = r.loss(y)
    assert r._proc_target is original
    np.testing.assert_array_equal(original[2][0], [1, 2, 3])
    loss.backward()
    assert torch.isfinite(y.grad).all()
    assert loss.item() == pytest.approx(r.measure(y.detach().numpy())[0][KEY])
    other = pickle.loads(pickle.dumps(r))
    assert not hasattr(other, "_proc_target")
    torch.testing.assert_close(other.loss(y), loss)
    assert r.loss(y.float()).dtype == torch.float32
    assert r._proc_target is not original


def test_uncovered_rows_and_history():
    x = np.array([[0, 0], [1, 0], [0, 2], [2, 1], [100, 100]], float)
    r = runner(x, 3)
    initial = x * 0.5
    y = torch.tensor(initial, requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert 4 not in r.orig_knn_indices and not y.grad[4].any()
    final, h = r.optimize(init=y, lr=0.05, steps=20, return_history=True)
    np.testing.assert_array_equal(initial, y.detach().numpy())
    np.testing.assert_array_equal(final[4], initial[4])
    assert len(h["loss"]) == 21 and h[KEY] == h["loss"]
    assert h[KEY][-1] < h[KEY][0]
    for index, z in [(0, initial), (-1, final)]:
        assert h[KEY][index] == pytest.approx(r.measure(z)[0][KEY], abs=1e-14)


def test_errors():
    x = np.array([0, 0, 0, 1.0])[:, None]
    with pytest.raises(ValueError, match="zero variance"):
        runner(x, 2).loss(torch.tensor(x))
    r = runner(np.arange(4.0)[:, None], 2)
    with pytest.raises(ValueError, match="dimension"):
        r.loss(torch.ones((4, 2)))
    with pytest.raises(ValueError, match="label"):
        r.loss(torch.tensor(x), label=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="float64"):
        runner(np.arange(4.0)[:, None] * 1e-200, 2).loss(torch.tensor(x).float())


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.random.default_rng(55).normal(size=(15, 10))
    r = runner(x, 5)
    y = torch.tensor(x[:, :2], dtype=torch.float32, device=device, requires_grad=True)
    loss = r.loss(y)
    assert loss.dtype == y.dtype and loss.device == y.device
    loss.backward()
    value, g = reference(x, y.detach().cpu().double().numpy(), r.orig_knn_indices)
    assert loss.item() == pytest.approx(value, abs=1e-6)
    np.testing.assert_allclose(y.grad.cpu(), g, atol=1e-6, rtol=0)
    same = torch.tensor(x, dtype=y.dtype, device=device, requires_grad=True)
    exact = r.loss(same)
    assert exact.item() < 1e-10
    exact.backward()
    assert torch.isfinite(same.grad).all()


@pytest.mark.parametrize("d,k", [(3, 6), (2, 3), (10, 4)])
def test_congruent_start_stays_fixed(d, k):
    x = np.random.default_rng(42).standard_normal((12, d))
    r = runner(x, k)
    init = x[:, ::-1] + 2.0
    final, h = r.optimize(init=init, steps=50, return_history=True)
    np.testing.assert_array_equal(final, init)
    assert h["loss"] == h[KEY] == [h[KEY][0]] * 51
    assert h[KEY][0] < 1e-27


def test_representable_residual_still_moves():
    x = np.random.default_rng(32).normal(size=(9, 6))
    init = x * (1 + 1e-9)
    r = runner(x, 2)
    result, h = r.optimize(init=init, steps=1, lr=1e-10, return_history=True)
    assert h[KEY][-1] < h[KEY][0]
    assert np.any(result != init)


def test_tiny_units_gradient_range():
    x = np.arange(4.0)[:, None] * 1e-314
    y = torch.tensor(x * 2, requires_grad=True)
    loss = runner(x, 2).loss(y)
    assert loss.item() == pytest.approx(1.0)
    with pytest.raises(FloatingPointError, match="gradient"):
        loss.backward()
