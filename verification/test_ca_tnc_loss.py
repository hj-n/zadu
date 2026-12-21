"""Class masks after ranking, fixed labels, and CA-T&C first derivatives."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .tnc_loss_reference import reference

torch = pytest.importorskip("torch")
X = np.array([[0, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [2, 2], [3, 0], [0, -1]], float)
Y = np.random.default_rng(42).standard_normal((len(X), 2))
LABEL = np.array(list("aaabbbbc"))
KEYS = ("trustworthiness", "continuity", "mean")


def runner(k=2, ties="expected", x=X, **kwargs):
    return ZADU([make_spec("ca_tnc", k=k, tie_method=ties)], x, **kwargs)


@pytest.mark.parametrize("ties", ["expected", "index"])
@pytest.mark.parametrize("k", [1, 2, 4, 6])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.7])
def test_dense_reference(k, tau, ties):
    r = runner(k, ties)
    y = torch.tensor(Y, requires_grad=True)
    t, c = reference(X, Y, k, tau, ties, labels=LABEL)
    for key, expected in [
        ("continuity", c),
        ("trustworthiness", t),
        ("mean", (t + c) / 2),
    ]:
        value = r.loss(y, label=LABEL, objective=key, temperature=tau)
        assert value.item() == pytest.approx(expected, abs=2e-12, rel=0)
        if key == "continuity":
            assert not r._rank_target.penalty.size
        value.backward()
        assert torch.isfinite(y.grad).all()
        y.grad = None


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("tau", [0.01, 0.1])
def test_independent_derivatives(key, tau):
    r = runner()
    y = torch.tensor(Y, requires_grad=True)
    loss = r.loss(y, label=LABEL, objective=key, temperature=tau)
    loss.backward()

    def f(z):
        vals = reference(X, z, 2, tau, labels=LABEL)
        return vals.mean() if key == "mean" else vals[KEYS.index(key)]

    expected = np.empty_like(Y)
    for idx in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[idx] = 1e-6
        expected[idx] = (f(Y + h) - f(Y - h)) / 2e-6
    np.testing.assert_allclose(y.grad.numpy(), expected, atol=2e-7, rtol=1e-5)
    assert y.grad.sum(0).abs().max() < 1e-12
    assert (y.grad * y).sum().abs() < 1e-12


@pytest.mark.parametrize("ties", ["expected", "index"])
@pytest.mark.parametrize("k", [1, 4, 6])
def test_cold_limit_with_original_ties(k, ties):
    r = runner(k, ties)
    exact = r.measure(Y, label=LABEL)[0]
    for key in KEYS[:2]:
        loss = r.loss(torch.tensor(Y), label=LABEL, objective=key, temperature=1e-7)
        assert loss.item() == pytest.approx(1 - exact["ca_" + key], abs=1e-13)


def test_same_class_gains_and_cross_class_losses_are_free():
    x = np.array([[0.0, 0.0], [1, 0], [1, 2], [0, 2]])
    y = x[[0, 2, 1, 3]]
    label = [0, 1, 0, 1]
    for a, b, v in [(x, y, 0.0), (y, x, 1.0)]:
        r = runner(1, x=a)
        for key in KEYS:
            loss = r.loss(torch.tensor(b), label=label, objective=key, temperature=1e-7)
            assert loss.item() == pytest.approx(v, abs=1e-12)


def test_all_distinct_labels_and_label_changes():
    r = runner()
    y = torch.tensor(Y, requires_grad=True)
    labels = torch.arange(len(X))
    t = ZADU([make_spec("tnc", k=2)], X)
    orig = r.loss(y, label=LABEL)
    torch.testing.assert_close(
        r.loss(y, label=labels, objective=KEYS[0]), t.loss(y, objective=KEYS[0])
    )
    loss = r.loss(y, label=labels, objective=KEYS[1])
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0
    torch.testing.assert_close(r.loss(y, label=LABEL), orig)
    assert r._rank_target.classes is None
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_rank_target")


def test_tied_projection_and_permutation():
    x = np.eye(4)
    labels = np.array([0, 1, 1, 0])
    r = runner(1, x=x)
    assert set(r.measure(x, label=labels)[0].values()) == {1.0}
    loss = r.loss(torch.tensor(x), label=labels, temperature=1e-5)
    assert loss.item() == pytest.approx(0.25)
    p = [1, 4, 0, 2, 6, 3, 7, 5]
    y = Y.copy()
    y[2] = y[3]
    torch.testing.assert_close(
        runner(x=X[p]).loss(torch.tensor(y[p]), label=LABEL[p]),
        runner().loss(torch.tensor(y), label=LABEL),
    )


@pytest.mark.parametrize("key", KEYS)
def test_history_and_limits(key):
    r = runner()
    final, h = r.optimize(
        Y, label=LABEL, steps=12, lr=0.02, objective=key, return_history=True
    )
    selected = KEYS[:2] if key == "mean" else (key,)
    assert set(h) == {"loss", *("soft_ca_" + s for s in selected)}
    assert len(h["loss"]) == 13 and h["loss"][-1] < h["loss"][0]
    np.testing.assert_allclose(
        1 - np.mean([h["soft_ca_" + s] for s in selected], axis=0), h["loss"]
    )
    assert h["loss"][-1] == pytest.approx(
        r.loss(torch.tensor(final), label=LABEL, objective=key).item()
    )
    if key == "mean":
        np.testing.assert_array_equal(
            final, r.optimize(Y, label=LABEL, steps=12, lr=0.02)
        )
    assert set(r.measure(final, label=LABEL)[0]) == {
        "ca_trustworthiness",
        "ca_continuity",
    }


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    call = getattr(runner(), method)
    y = torch.tensor(Y)
    for bad in [None, LABEL[:-1], LABEL[:, None], [0] * 8, [np.nan] * 8]:
        with pytest.raises(ValueError, match=r"label|class"):
            call(y, label=bad)
    with pytest.raises(ValueError, match="objective"):
        call(y, label=LABEL, objective="all")
    with pytest.raises(ValueError, match="temperature"):
        call(y, label=LABEL, temperature=0)
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(y * 0, label=LABEL)


def test_geodesic_limit():
    x = np.random.default_rng(123).standard_normal((len(Y), 2)) / 4
    r = runner(x=x, geodesic=True)
    exact = r.measure(Y, label=LABEL)[0]
    for key in KEYS[:2]:
        assert 1 - r.loss(
            torch.tensor(Y), label=LABEL, temperature=1e-6, objective=key
        ).item() == pytest.approx(exact["ca_" + key])


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    r = runner()
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    label = torch.tensor([1, 1, 1, 2, 2, 2, 2, 3], device=device)
    value = r.loss(y, label=label)
    assert value.device == y.device and value.dtype == y.dtype
    value.backward()
    ref = y.detach().cpu().double().requires_grad_()
    expected = r.loss(ref, label=LABEL)
    expected.backward()
    torch.testing.assert_close(y.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)
    assert value.item() == pytest.approx(expected.item(), abs=2e-6)
