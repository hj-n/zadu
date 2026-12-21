"""Topographic Product with refreshed neighbor orders and signed history."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .topo_grid import grid
from .topo_loss_reference import score

torch = pytest.importorskip("torch")
rng = np.random.default_rng(16)
X, Y = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
KEY = "topographic_product"


def runner(k=3, x=X, **kwargs):
    return ZADU([make_spec("topo", k=k)], x, **kwargs)


@pytest.mark.parametrize("case", read("fixtures/topo.json"), ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    r = ZADU([make_spec("topo", **case["params"])], data["original"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    expected = case["expected"][KEY]
    loss = r.loss(y)
    assert loss.item() == pytest.approx(expected**2, abs=1e-12, rel=1e-13)
    loss.backward()
    assert torch.isfinite(y.grad).all()
    _, h = r.optimize(init=y, steps=1, lr=1e-4, return_history=True)
    assert h[KEY][0] == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("k", [1, 2, 4, 6, 7, None])
def test_gradient_against_direct_prefixes(k):
    y = torch.tensor(Y, requires_grad=True)
    r = runner(k)
    loss = r.loss(y)
    expected = score(X, Y, k)
    assert loss.item() == pytest.approx(expected**2, abs=1e-14)
    loss.backward()
    grad = np.empty_like(Y)
    for idx in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[idx] = 1e-6
        grad[idx] = (score(X, Y + h, k) ** 2 - score(X, Y - h, k) ** 2) / 2e-6
    assert np.linalg.norm(grad) > 1e-6
    np.testing.assert_allclose(y.grad.numpy(), grad, atol=2e-9, rtol=1e-5)


def test_refresh_across_steps_and_cache_lifetime():
    r = runner()
    y = torch.tensor(Y, requires_grad=True)
    with torch.inference_mode():
        first = r.loss(y)
    cache = r._topo_target
    assert torch.autograd.gradcheck(lambda z: 2.5 * r.loss(z), (y,))
    assert first == r.loss(y)
    assert cache is r._topo_target
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_topo_target")
    original = Y.copy()
    final, h = r.optimize(init=y, steps=7, lr=0.07, return_history=True)
    assert set(h) == {"loss", KEY}
    assert len(h["loss"]) == 8
    np.testing.assert_array_equal(original, y.detach().numpy())
    assert h[KEY][-1] == pytest.approx(r.measure(final)[0][KEY], abs=1e-13)
    np.testing.assert_allclose(h["loss"], np.square(h[KEY]))
    # Independently re-evaluate every ordering on the Adam trajectory.
    z = y.detach().clone().requires_grad_()
    opt = torch.optim.Adam([z], lr=0.07)
    for i in range(8):
        assert h[KEY][i] == pytest.approx(score(X, z.detach().numpy(), 3), abs=1e-13)
        if i < 7:
            opt.zero_grad()
            r.loss(z).backward()
            opt.step()
    np.testing.assert_allclose(z.detach().numpy(), final)
    assert not np.array_equal(
        np.argsort(np.linalg.norm(Y[:, None] - Y, axis=2)),
        np.argsort(np.linalg.norm(final[:, None] - final, axis=2)),
    )


def test_full_last_prefix_is_constant():
    n = len(X)
    y = torch.tensor(Y, requires_grad=True)
    full = runner(None).loss(y)
    short = runner(n - 2).loss(y)
    scale = ((n - 2) / (n - 1)) ** 2
    torch.testing.assert_close(full, short * scale)
    torch.testing.assert_close(
        torch.autograd.grad(full, y)[0], torch.autograd.grad(short * scale, y)[0]
    )


@pytest.mark.parametrize("m", [2, 4, 21])
def test_disjoint_neighborhoods_zero_gradient(m):
    data = grid(m)
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    r = runner(m - 1, data["original"])
    loss = r.loss(y)
    assert abs(loss.item()) < 1e-25
    loss.backward()
    assert y.grad.abs().max().item() < 1e-14
    r.measure(y.detach().numpy())
    for a, b in zip(r.orig_knn_indices, r.emb_knn_indices, strict=True):
        assert set(a).isdisjoint(b)


@pytest.mark.parametrize("k", [1, None])
def test_two_points(k):
    y = torch.tensor([[0.0], [2.0]], requires_grad=True)
    loss = runner(k, [[0], [3]]).loss(y)
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(y.grad) == 0


@pytest.mark.parametrize("factor", [1.0, 2.0**-600, 2.0**600])
def test_units_and_translation(factor):
    y = torch.tensor(Y, requires_grad=True)
    z = torch.tensor((Y + 1.0) * factor, requires_grad=True)
    a = runner().loss(y)
    b = runner(3, X * factor).loss(z)
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(y.grad, z.grad * factor, rtol=1e-11, atol=1e-12)
    assert abs((y.detach() * y.grad).sum().item()) < 1e-13
    assert y.grad.sum(dim=0).abs().max().item() < 1e-13


def test_overflowing_coordinate_difference():
    x = np.array([0.0, 1.0, 3.0, 4.0])[:, None]
    y = torch.tensor(
        [[-1.4e308], [1.4e308], [1.1e308], [0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r = runner(1, x)
    v = r.loss(y)
    assert v.item() == pytest.approx(r.measure(y.detach().numpy())[0][KEY] ** 2)
    v.backward()
    assert torch.isfinite(y.grad).all()


def test_no_distance_cache(monkeypatch):
    from zadu import _topo_loss

    y = torch.tensor(Y, requires_grad=True)
    a = runner().loss(y)
    monkeypatch.setattr(_topo_loss, "_LOG_CACHE_BYTES", 0)
    r = runner()
    b = r.loss(y)
    assert r._topo_target[1] is None
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(
        torch.autograd.grad(a, y)[0], torch.autograd.grad(b, y)[0]
    )


def test_geodesic():
    x = X[:, :2] / 4
    r = runner(3, x, geodesic=True)
    y = torch.tensor(Y, requires_grad=True)
    assert r.loss(y).item() == pytest.approx(r.measure(Y)[0][KEY] ** 2, abs=1e-14)
    assert torch.autograd.gradcheck(r.loss, (y,))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    z = y.detach().cpu().double().requires_grad_()
    r = runner()
    a = r.loss(y)
    b = r.loss(z)
    a.backward()
    b.backward()
    assert a.device == y.device and a.dtype == y.dtype
    torch.testing.assert_close(a.cpu(), b.float())
    torch.testing.assert_close(y.grad.cpu(), z.grad.float())


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_rejections(method):
    f = getattr(runner(), method)
    y = torch.tensor(Y)
    for key, value in [
        ("temperature", 0.05),
        ("objective", "mean"),
        ("label", np.arange(len(Y))),
    ]:
        with pytest.raises(ValueError, match=key):
            f(y, **{key: value})
    y[0] = y[1]
    with pytest.raises(ValueError, match="zero-distance embedded"):
        f(y)
    x = X.copy()
    x[0] = x[1]
    with pytest.raises(ValueError, match="zero-distance original"):
        getattr(runner(x=x), method)(torch.tensor(Y))


def test_positive_start_can_improve_without_recovering_any_neighbor():
    x = np.array([0.0, 1.0, 3.0, 4.0])[:, None]
    y = np.array([0.0, 3.0, 8.0, 1.0])[:, None]
    r = runner(1, x)
    z, h = r.optimize(init=y, steps=100, lr=0.03 * float(y.std()), return_history=True)
    assert h[KEY][0] > 0.09
    assert abs(h[KEY][-1]) < 0.001
    for points in (y, z):
        r.measure(points)
        assert not np.any(r.orig_knn_indices == r.emb_knn_indices)
