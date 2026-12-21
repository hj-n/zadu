"""Soft nearest-centroid margins and their relationship to strict DSC."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .dsc_loss_reference import dense_loss

torch = pytest.importorskip("torch")
LABELS = np.array([4, -1, 4, 3, 5, 5, 4, 5, 3])
Y = np.random.default_rng(1).normal(size=(len(LABELS), 3))


def runner(y=Y, tie_method="strict", **kwargs):
    # DSC uses only projected coordinates, even with a constant original.
    return ZADU(
        [make_spec("dsc", tie_method=tie_method)], np.zeros((len(y), 2)), **kwargs
    )


@pytest.mark.parametrize("ties", ["strict", "first_label"])
@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1, 1.0, 30.0])
def test_dense_reference(tau, ties):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner(tie_method=ties).loss(y, label=LABELS, temperature=tau)
    assert loss.item() == pytest.approx(dense_loss(Y, LABELS, tau), abs=1e-14)
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.10, 0.7])
def test_all_moving_centers_and_scale(tau):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner().loss(y, label=LABELS, temperature=tau)
    loss.backward()
    expected = np.empty_like(Y)
    for index in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[index] = 1e-6
        expected[index] = (
            dense_loss(Y + h, LABELS, tau) - dense_loss(Y - h, LABELS, tau)
        ) / 2e-6
    np.testing.assert_allclose(y.grad.numpy(), expected, rtol=1e-6, atol=1e-9)
    assert np.linalg.norm(expected) > 0.01


def test_upstream_and_second_derivatives():
    y = torch.tensor(Y, requires_grad=True)
    r = runner()

    def f(z):
        return 2.3 * r.loss(z, label=LABELS, temperature=0.3)

    assert torch.autograd.gradcheck(f, (y,))
    assert torch.autograd.gradgradcheck(f, (y,))


@pytest.mark.parametrize("ties, exact", [("strict", 0.75), ("first_label", 1.0)])
def test_tied_own_class_receives_half_credit_only_during_training(ties, exact):
    y = torch.tensor(
        [[0.0], [4.0], [5.0], [7.0]], dtype=torch.float64, requires_grad=True
    )
    label = np.array(list("aabb"))
    r = runner(y, ties)
    value = r.loss(y, label=label, temperature=1e-4)
    assert 1.0 - value.item() == pytest.approx(0.875)
    value.backward()
    assert torch.isfinite(y.grad).all() and y.grad.norm() > 0
    assert (
        r.measure(y.detach().numpy(), label=label)[0]["distance_consistency"] == exact
    )


def test_identical_centers():
    y = torch.tensor([[-1.0], [1.0], [-2.0], [2.0]], requires_grad=True)
    label = [0, 0, 1, 1]
    r = runner(y)
    loss = r.loss(y, label=label)
    assert loss.item() == pytest.approx(0.5)
    assert r.measure(y.detach().numpy(), label=label)[0]["distance_consistency"] == 0
    loss.backward()
    assert torch.isfinite(y.grad).all()


def test_nearest_rival_tie_and_singletons():
    y = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64, requires_grad=True)
    r = runner(y)
    labels = np.arange(3)
    a = r.loss(y, label=labels, temperature=0.8)
    a.backward()
    assert a.item() == pytest.approx(dense_loss(y.detach().numpy(), labels, 0.8))
    # Reflection symmetry requires splitting the middle point's derivative.
    torch.testing.assert_close(y.grad, -y.grad.flip(0))
    assert y.grad[1].item() == pytest.approx(0.0, abs=1e-14)
    assert r.measure(y.detach().numpy(), label=labels)[0]["distance_consistency"] == 1


def test_tie_free_cold_limit():
    r = runner()
    exact = r.measure(Y, label=LABELS)[0]["distance_consistency"]
    assert 0 < exact < 1
    assert 1 - r.loss(
        torch.tensor(Y), label=LABELS, temperature=1e-7
    ).item() == pytest.approx(exact)


def test_invariant_to_label_names_and_row_order():
    order = np.random.default_rng(97).permutation(len(Y))
    y = torch.tensor(Y, requires_grad=True)
    z = y[order].detach().requires_grad_()
    a = runner().loss(y, label=LABELS)
    b = runner().loss(z, label=(-LABELS[order]).astype(str))
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(y.grad[order], z.grad)


@pytest.mark.parametrize("factor", [2.0**-600, 1.0, 2.0**600])
def test_rigid_motion_and_units(factor):
    q = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))[0]
    y = torch.tensor(Y, requires_grad=True)
    z = torch.tensor((Y @ q + 4.0) * factor, requires_grad=True)
    a = runner().loss(y, label=LABELS)
    b = runner().loss(z, label=LABELS)
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    np.testing.assert_allclose(y.grad.numpy() @ q, z.grad.numpy() * factor, atol=1e-12)
    assert abs((y.detach() * y.grad).sum().item()) < 1e-13


def test_fixed_labels_per_run_and_history():
    r = runner()
    original = Y.copy()
    y = torch.tensor(Y)
    labels = torch.tensor(LABELS)
    with torch.inference_mode():
        out, h = r.optimize(init=y, label=labels, steps=6, lr=0.01, return_history=True)
    assert set(h) == {"loss", "soft_distance_consistency"}
    assert len(h["loss"]) == 7
    np.testing.assert_allclose(
        1 - np.asarray(h["loss"]), h["soft_distance_consistency"]
    )
    assert h["loss"][0] == pytest.approx(dense_loss(Y, LABELS, 0.05))
    assert h["loss"][-1] == pytest.approx(dense_loss(out, LABELS, 0.05))
    assert h["loss"][-1] < h["loss"][0]
    np.testing.assert_array_equal(y.numpy(), original)
    np.testing.assert_array_equal(labels.numpy(), LABELS)
    assert r.loss(y, label=LABELS[::-1]).item() == pytest.approx(
        dense_loss(Y, LABELS[::-1], 0.05)
    )


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device_repeated_rows(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data = Y.copy()
    data[2] = data[0]
    y = torch.tensor(data, dtype=torch.float32, device=device, requires_grad=True)
    z = y.detach().cpu().double().requires_grad_()
    a = runner().loss(y, label=torch.tensor(LABELS, device=device), temperature=0.3)
    b = runner().loss(z, label=LABELS, temperature=0.3)
    a.backward()
    b.backward()
    assert a.device == y.device and a.dtype == y.dtype
    torch.testing.assert_close(a.cpu(), b.float())
    torch.testing.assert_close(y.grad.cpu(), z.grad.float(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("method", ["loss", "optimize"])
@pytest.mark.parametrize(
    "label", [None, [1], LABELS[:, None], np.ones(len(Y)), LABELS * np.nan]
)
def test_bad_labels(method, label):
    with pytest.raises(ValueError, match=r"label|class"):
        getattr(runner(), method)(torch.tensor(Y), label=label)


@pytest.mark.parametrize("tau", [0, -1.0, np.inf, np.nan, True, "0.1", 1e-320, 1e50])
def test_invalid_temperature(tau):
    with pytest.raises((ValueError, TypeError), match="temperature"):
        runner().loss(
            torch.tensor(Y, dtype=torch.float32), label=LABELS, temperature=tau
        )


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_rejections(method):
    f = getattr(runner(), method)
    with pytest.raises(ValueError, match="objective"):
        f(torch.tensor(Y), label=LABELS, objective="mean")
    with pytest.raises(ValueError, match=r"collapsed|coincide"):
        f(torch.zeros_like(torch.tensor(Y)), label=LABELS)
    with pytest.raises(NotImplementedError, match="memory budget"):
        getattr(runner(max_memory_bytes=8192), method)(torch.tensor(Y), label=LABELS)
