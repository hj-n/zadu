"""Differentiate false mass and independently recompute missing mass."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .lcmc_loss_reference import reference

torch = pytest.importorskip("torch")
X = np.array([[0, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [2, 2], [3, 0], [0, -1]], float)
Y = np.random.default_rng(42).standard_normal((len(X), 2))


def runner(k=3, x=X, **kwargs):
    return ZADU([make_spec("lcmc", k=k)], x, **kwargs)


@pytest.mark.parametrize("k", [1, 2, 4, 6, 7])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.7])
def test_oracle_and_bounds(k, tau):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner(k).loss(y, temperature=tau)
    assert loss.item() == pytest.approx(reference(X, Y, k, tau), rel=0, abs=3e-12)
    assert 0 <= loss.item() <= min(1, (len(X) - 1 - k) / k) + 1e-12
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("k,tau", [(1, 0.12), (3, 0.004), (3, 0.05), (6, 0.1)])
def test_gradient_and_invariance(k, tau):
    r = runner(k)

    def f(y):
        return r.loss(y, temperature=tau)

    y = torch.tensor(Y, requires_grad=True)
    assert torch.autograd.gradcheck(f, (y,), atol=2e-7, rtol=1e-5)
    value = f(y)
    grad = torch.autograd.grad(value, y)[0]
    assert grad.sum(dim=0).abs().max() < 1e-12
    assert (grad * y).sum().abs() < 1e-12
    for scale in [1e-200, 1e200]:
        z = (scale * y.detach()).requires_grad_()
        other = f(z)
        torch.testing.assert_close(other, value)
        torch.testing.assert_close(torch.autograd.grad(other, z)[0] * scale, grad)
    torch.testing.assert_close(f(3 + y.flip(1)), value)


@pytest.mark.parametrize("k", [1, 3, 6, 7])
def test_cold_limit_with_index_ties_in_x(k):
    r = runner(k)
    exact = r.measure(Y)[0]["lcmc"]
    loss = r.loss(torch.tensor(Y), temperature=1e-7)
    assert 1.0 - k / (len(X) - 1) - loss.item() == pytest.approx(exact, abs=1e-13)


def test_tied_projection():
    x = np.eye(4)
    r = runner(1, x)
    assert r.measure(x)[0]["lcmc"] == pytest.approx(2 / 3)
    y = torch.tensor(x, requires_grad=True)
    loss = r.loss(y, temperature=1e-6)
    assert loss.item() == pytest.approx(2 / 3, abs=1e-13)
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("n", [2, 8])
@pytest.mark.parametrize("collapsed", [True, False])
def test_full_neighborhood(n, collapsed):
    r = runner(n - 1, X[:n])
    y = torch.tensor(Y[:n] * int(not collapsed), requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0
    z, h = r.optimize(y, steps=2, return_history=True)
    np.testing.assert_array_equal(z, y.detach().numpy())
    assert h["soft_lcmc"] == h["loss"] == [0.0] * 3


def test_history_and_sparse_target():
    r = runner()
    y = Y.copy()
    final, h = r.optimize(y, steps=20, lr=0.02, return_history=True)
    np.testing.assert_array_equal(y, Y)
    assert set(h) == {"loss", "soft_lcmc"}
    assert len(h["loss"]) == 21 and h["loss"][-1] < h["loss"][0]
    np.testing.assert_allclose(
        1.0 - 3 / (len(X) - 1) - np.array(h["loss"]), h["soft_lcmc"]
    )
    assert h["loss"][-1] == pytest.approx(
        r.loss(torch.tensor(final), temperature=0.05).item()
    )
    assert not r._rank_target.penalty.size
    assert len(r._rank_target.neighbors) == len(X) * 3
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_rank_target")
    assert set(r.measure(final)[0]) == {"lcmc"}


def test_negative_scores_and_tie_free_limit():
    x = np.arange(4, dtype=float)[:, None]
    y = np.array([1.0, 3.0, 0.0, 2.0])[:, None]
    r = runner(1, x)
    assert r.measure(y)[0]["lcmc"] < 0
    _, h = r.optimize(y, steps=1, temperature=1e-6, return_history=True)
    assert h["soft_lcmc"][0] == pytest.approx(r.measure(y)[0]["lcmc"])


def test_default_and_geodesic():
    x = np.arange(44, dtype=float).reshape(22, 2)
    y = torch.tensor(np.random.default_rng(4).standard_normal((22, 2)))
    value = ZADU([make_spec("lcmc")], x).loss(y)
    assert value.item() == pytest.approx(reference(x, y.numpy(), 20, 0.05))
    r = runner(x=x, geodesic=True)
    assert 1.0 - 3 / 21 - r.loss(y, temperature=1e-8).item() == pytest.approx(
        r.measure(y.numpy())[0]["lcmc"]
    )


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    y = torch.tensor(Y)
    call = getattr(runner(), method)
    with pytest.raises(ValueError, match="objective"):
        call(y, objective="mean")
    with pytest.raises(ValueError, match="temperature"):
        call(y, temperature=-0.01)
    with pytest.raises(ValueError, match="label"):
        call(y, label=np.arange(len(X)))
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(torch.zeros_like(y))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device_and_repeated_points(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    coords = Y.copy()
    coords[1] = coords[2]
    y = torch.tensor(coords, dtype=torch.float32, device=device, requires_grad=True)
    r = runner()
    with torch.inference_mode():
        r.loss(y)
    value = r.loss(y)
    assert value.device == y.device and value.dtype == y.dtype
    value.backward()
    ref = y.detach().cpu().double().requires_grad_()
    expected = r.loss(ref)
    expected.backward()
    torch.testing.assert_close(y.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)
    assert value.item() == pytest.approx(expected.item(), abs=2e-6)
