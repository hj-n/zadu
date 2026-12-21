"""Soft ND, including both active signs and both graph conventions."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .nd_loss_reference import energies

torch = pytest.importorskip("torch")
MODES = ("directed", "undirected")
X, Y = np.random.default_rng(42).standard_normal((2, 8, 2))


def runner(mode, k=3, x=X, **kwargs):
    return ZADU([make_spec("nd", k=k, graph_mode=mode)], x, **kwargs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", [1, 3, 6, 7])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.7])
def test_dense_reference(mode, k, tau):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner(mode, k).loss(y, temperature=tau)
    assert loss.item() == pytest.approx(
        max(energies(X, Y, k, tau, mode)), rel=1e-11, abs=1e-12
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k,tau", [(1, 0.12), (3, 0.05), (6, 0.2)])
def test_both_active_signs_against_reference_derivatives(mode, k, tau):
    seen = set()
    for x, y in [(X, Y), (Y, X)]:
        pos, neg = energies(x, y, k, tau, mode)
        assert abs(pos - neg) > 1e-6
        seen.add(pos > neg)
        r = runner(mode, k, x)
        v = torch.tensor(y, requires_grad=True)
        loss = r.loss(v, temperature=tau)
        loss.backward()
        expected = np.empty_like(y)
        for idx in np.ndindex(y.shape):
            h = np.zeros_like(y)
            h[idx] = 1e-6
            expected[idx] = (
                max(energies(x, y + h, k, tau, mode))
                - max(energies(x, y - h, k, tau, mode))
            ) / 2e-6
        np.testing.assert_allclose(v.grad.numpy(), expected, atol=2e-7, rtol=1e-5)
        assert v.grad.sum(0).abs().max() < 1e-10
        assert (v.grad * v).sum().abs() < 1e-10
        torch.testing.assert_close(r.loss(3 + v.flip(1), temperature=tau), loss)
    assert len(seen) == 2


def test_equal_nonzero_residual_energies():
    from zadu._nd_loss import _select_residual

    d = np.array([[0.0, 2.0, -2.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    saved = d.copy()
    assert _select_residual(d) == 8.0
    np.testing.assert_array_equal(d, saved / 2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_identity_and_units(mode, scale):
    x = scale * X
    r = runner(mode, x=x)
    y = torch.tensor(x, requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0
    z, h = r.optimize(y, steps=2, return_history=True)
    np.testing.assert_array_equal(z, x)
    assert h["soft_neighbor_dissimilarity"] == h["loss"] == [0.0] * 3
    q = torch.tensor(scale * Y, requires_grad=True)
    ref = torch.tensor(Y, requires_grad=True)
    torch.testing.assert_close(r.loss(q), runner(mode).loss(ref))
    r.loss(q).backward()
    runner(mode).loss(ref).backward()
    torch.testing.assert_close(q.grad * scale, ref.grad)


@pytest.mark.parametrize("mode", MODES)
def test_cache_history_and_default(mode):
    r = runner(mode)
    v = torch.tensor(Y)
    first = r.loss(v)
    key = r._nd_target
    assert r.loss(v, temperature=0.05) == first
    assert r._nd_target is key
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_nd_target")
    other = r.loss(v, temperature=0.15)
    assert r._nd_target is not key
    assert other.item() == pytest.approx(max(energies(X, Y, 3, 0.15, mode)))
    z, h = r.optimize(v, steps=10, lr=0.01, return_history=True)
    assert set(h) == {"soft_neighbor_dissimilarity", "loss"}
    np.testing.assert_allclose(h["soft_neighbor_dissimilarity"], np.sqrt(h["loss"]))
    assert len(h["loss"]) == 11 and h["loss"][-1] < h["loss"][0] == first.item()
    assert h["loss"][-1] == pytest.approx(max(energies(X, z, 3, 0.05, mode)))
    assert set(r.measure(z)[0]) == {"neighbor_dissimilarity"}


@pytest.mark.parametrize("mode", MODES)
def test_exact_limit_and_changed_neighbor_identity(mode):
    for k in (1, 3, 6):
        r = runner(mode, k)
        exact = r.measure(Y)[0]["neighbor_dissimilarity"]
        assert r.loss(torch.tensor(Y), temperature=1e-8).item() == pytest.approx(
            exact**2, abs=1e-12
        )
    x = np.array([0.0, 1.0, 7.0, 9.0])[:, None]
    y = x[[0, 2, 1, 3]]
    r = runner(mode, 1, x)
    assert r.measure(y)[0]["neighbor_dissimilarity"] == 0
    assert r.loss(torch.tensor(y), temperature=1e-6).item() == 0


@pytest.mark.parametrize("mode", MODES)
def test_ties_and_permutation(mode):
    x = np.eye(5)
    y = Y[:5].copy()
    y[0] = y[1]
    perm = [1, 3, 2, 4, 0]
    value = runner(mode, 1, x).loss(torch.tensor(y))
    assert value.item() == pytest.approx(max(energies(x, y, 1, 0.05, mode)))
    torch.testing.assert_close(
        runner(mode, 1, x[perm]).loss(torch.tensor(y[perm])), value
    )
    assert runner(mode, 1, x).loss(torch.tensor(x)).item() == 0


@pytest.mark.parametrize("mode", MODES)
def test_geodesic(mode):
    x = X / 4
    latitude = x[:, 1]
    lon = x[:, 0]
    cos = np.cos(latitude)
    xyz = np.column_stack([cos * np.cos(lon), cos * np.sin(lon), np.sin(latitude)])
    d = np.arccos(np.clip(xyz @ xyz.T, -1, 1))
    v = runner(mode, 3, x, geodesic=True).loss(torch.tensor(Y))
    assert v.item() == pytest.approx(max(energies(x, Y, 3, 0.05, mode, d)), abs=1e-11)


@pytest.mark.parametrize("mode", MODES)
def test_full_neighborhood_even_when_collapsed(mode):
    r = runner(mode, 7, X * 0)
    y = torch.zeros_like(torch.tensor(Y), requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0
    z, h = r.optimize(y, steps=2, return_history=True)
    assert not z.any()
    assert h["loss"] == h["soft_neighbor_dissimilarity"] == [0.0] * 3


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    call = getattr(runner("directed"), method)
    y = torch.tensor(Y)
    for key, value in [
        ("temperature", 0),
        ("objective", "mean"),
        ("label", np.arange(len(Y))),
    ]:
        with pytest.raises(ValueError, match=key):
            call(y, **{key: value})
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(y * 0)
    with pytest.raises(ValueError, match="collapsed original"):
        getattr(runner("directed", x=X * 0), method)(y)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_repeated_points_and_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = Y.copy()
    y[1] = y[2]
    r = runner("undirected")
    v = torch.tensor(y, dtype=torch.float32, device=device, requires_grad=True)
    with torch.inference_mode():
        r.loss(v)
    loss = r.loss(v)
    assert loss.device == v.device and loss.dtype == v.dtype
    loss.backward()
    ref = v.detach().cpu().double().requires_grad_()
    expected = r.loss(ref)
    expected.backward()
    torch.testing.assert_close(v.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)
    assert loss.item() == pytest.approx(expected.item(), abs=2e-6)


def test_multiblock_default_and_upstream_chain_rule():
    x, y = np.random.default_rng(134).normal(size=(2, 512, 2))
    r = ZADU([make_spec("nd")], x)
    u = torch.tensor(y, requires_grad=True)
    value = r.loss(u)
    (value * 2.5).backward()
    expected = runner("directed", 20, x)
    v = torch.tensor(y, requires_grad=True)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        other = expected.loss(v, temperature=0.05)
        other.backward()
    finally:
        torch.set_num_threads(old)
    torch.testing.assert_close(other, value, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(u.grad, 2.5 * v.grad, rtol=1e-10, atol=1e-10)
    assert r.loss(torch.tensor(x)).item() == 0
