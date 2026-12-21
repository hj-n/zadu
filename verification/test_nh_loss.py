"""Soft NH against a dense oracle, exact NH, and independent derivatives."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .nh_loss_reference import reference

torch = pytest.importorskip("torch")
Y = np.random.default_rng(42).standard_normal((8, 2))
LABEL = np.array(list("aaabbbbc"))


def runner(k=3, x=Y):
    return ZADU([make_spec("nh", k=k)], x)


@pytest.mark.parametrize("k", [1, 2, 4, 6, 7])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.7])
def test_oracle_and_class_size_bounds(k, tau):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner(k).loss(y, label=LABEL, temperature=tau)
    assert loss.item() == pytest.approx(reference(Y, LABEL, k, tau), rel=0, abs=3e-12)
    sizes = np.equal.outer(LABEL, LABEL).sum(axis=1)
    lo = np.maximum(0, k - (len(Y) - sizes)).mean() / k
    hi = np.minimum(k, sizes - 1).mean() / k
    assert lo - 1e-12 <= 1 - loss.item() <= hi + 1e-12
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("k,tau", [(1, 0.12), (3, 0.004), (3, 0.05), (6, 0.1)])
def test_gradient_against_independent_finite_differences(k, tau):
    r = runner(k)
    y = torch.tensor(Y, requires_grad=True)
    value = r.loss(y, label=LABEL, temperature=tau)
    value.backward()
    expected = np.empty_like(Y)
    for idx in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[idx] = 1e-6
        expected[idx] = (
            reference(Y + h, LABEL, k, tau) - reference(Y - h, LABEL, k, tau)
        ) / 2e-6
    np.testing.assert_allclose(y.grad.numpy(), expected, atol=2e-7, rtol=1e-5)
    assert y.grad.sum(dim=0).abs().max() < 1e-12
    assert (y.grad * y).sum().abs() < 1e-12
    for scale in [1e-200, 1e200]:
        z = (scale * y.detach()).requires_grad_()
        other = r.loss(z, label=LABEL, temperature=tau)
        torch.testing.assert_close(other, value)
        torch.testing.assert_close(torch.autograd.grad(other, z)[0] * scale, y.grad)


@pytest.mark.parametrize("k", [1, 3, 6, 7])
def test_cold_limit(k):
    r = runner(k)
    exact = r.measure(Y, label=LABEL)[0]["neighborhood_hit"]
    loss = r.loss(torch.tensor(Y), label=LABEL, temperature=1e-7)
    assert 1.0 - loss.item() == pytest.approx(exact, abs=1e-13)


def test_tied_cutoff_shares_mass():
    y = np.array([[0.0], [1.0], [-1.0]])
    r = runner(1, y)
    labels = ["a", "a", "b"]
    assert r.measure(y, label=labels)[0]["neighborhood_hit"] == pytest.approx(2 / 3)
    v = torch.tensor(y, requires_grad=True)
    loss = r.loss(v, label=labels, temperature=1e-6)
    assert loss.item() == pytest.approx(0.5, abs=1e-13)
    loss.backward()
    assert torch.isfinite(v.grad).all()


@pytest.mark.parametrize("k,label", [(3, [0] * 8), (2, np.arange(8)), (7, LABEL)])
@pytest.mark.parametrize("collapsed", [True, False])
def test_constant_scores(k, label, collapsed):
    r = runner(k)
    y = torch.tensor(Y * int(not collapsed), requires_grad=True)
    exact = r.measure(y.detach().numpy(), label=label)[0]["neighborhood_hit"]
    loss = r.loss(y, label=label)
    loss.backward()
    assert loss.item() == 1 - exact and torch.count_nonzero(y.grad) == 0
    z, h = r.optimize(y, label=label, steps=2, return_history=True)
    np.testing.assert_array_equal(z, y.detach().numpy())
    assert h["soft_neighborhood_hit"] == [exact] * 3
    assert h["loss"] == [1 - exact] * 3


def test_history_and_fixed_labels_without_original_geometry():
    r = runner(x=np.zeros_like(Y))
    init = Y.copy()
    final, h = r.optimize(init, label=LABEL, steps=20, lr=0.02, return_history=True)
    np.testing.assert_array_equal(init, Y)
    assert set(h) == {"loss", "soft_neighborhood_hit"}
    assert len(h["loss"]) == 21 and h["loss"][-1] < h["loss"][0]
    np.testing.assert_allclose(1 - np.array(h["loss"]), h["soft_neighborhood_hit"])
    assert h["loss"][-1] == pytest.approx(reference(final, LABEL, 3, 0.05))
    assert not hasattr(r, "_rank_target")
    t = torch.tensor(Y)
    perm = [2, 0, 1, 6, 5, 4, 3, 7]
    loss = r.loss(t, label=LABEL)
    torch.testing.assert_close(runner().loss(t[perm], label=LABEL), loss)
    codes = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, -1.0], requires_grad=True)
    torch.testing.assert_close(r.loss(t, label=codes), loss)
    assert r.loss(t, label=LABEL[::-1]).item() == pytest.approx(
        reference(Y, LABEL[::-1], 3, 0.05)
    )
    assert r.loss(t, label=LABEL[::-1]).item() != pytest.approx(loss.item())


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    call = getattr(runner(), method)
    y = torch.tensor(Y)
    for bad in (None, LABEL[:-1], LABEL[:, None], [np.nan] * 8):
        with pytest.raises(ValueError, match="label"):
            call(y, label=bad)
    with pytest.raises(ValueError, match="objective"):
        call(y, label=LABEL, objective="mean")
    with pytest.raises(ValueError, match="temperature"):
        call(y, label=LABEL, temperature=-0.01)
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(torch.zeros_like(y), label=LABEL)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device_and_repeated_points(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    coords = Y.copy()
    coords[1] = coords[2]
    y = torch.tensor(coords, dtype=torch.float32, device=device, requires_grad=True)
    label = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2], device=device)
    r = runner()
    with torch.inference_mode():
        r.loss(y, label=label)
    value = r.loss(y, label=label)
    assert value.device == y.device and value.dtype == y.dtype
    value.backward()
    ref = y.detach().cpu().double().requires_grad_()
    expected = r.loss(ref, label=LABEL)
    expected.backward()
    torch.testing.assert_close(y.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)
    assert value.item() == pytest.approx(expected.item(), abs=2e-6)
