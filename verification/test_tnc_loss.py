"""Soft T&C, independent small-array values, first derivatives and hard limits."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .tnc_loss_reference import reference

torch = pytest.importorskip("torch")
KEYS = ("trustworthiness", "continuity", "mean")
X = np.array(
    [[0, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [2, 2], [3, 0], [0, -1]], dtype=float
)
Y = np.random.default_rng(42).standard_normal((len(X), 2))


def runner(k=2, ties="expected", x=X, **kwargs):
    return ZADU([make_spec("tnc", k=k, tie_method=ties)], x, **kwargs)


@pytest.mark.parametrize("ties", ["expected", "index"])
@pytest.mark.parametrize("k", [1, 2, 4, 6])
@pytest.mark.parametrize("tau", [0.002, 0.05, 0.7])
def test_dense_reference(k, tau, ties):
    r = runner(k, ties)
    y = torch.tensor(Y, requires_grad=True)
    t, c = reference(X, Y, k, tau, ties)
    # Start with continuity, then promote the prefix cache to full penalties.
    for key, expected in [
        ("continuity", c),
        ("trustworthiness", t),
        ("mean", (t + c) / 2),
    ]:
        value = r.loss(y, objective=key, temperature=tau)
        assert value.item() == pytest.approx(expected, abs=2e-12, rel=0)
        if key == "continuity":
            assert not r._rank_target.penalty.size
        value.backward()
        assert torch.isfinite(y.grad).all()
        y.grad = None


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("tau", [0.004, 0.1])
def test_gradient_and_invariance(key, tau):
    r = runner()

    def f(y):
        return r.loss(y, objective=key, temperature=tau)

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


@pytest.mark.parametrize("k", [1, 4, 6])
@pytest.mark.parametrize("ties", ["index", "expected"])
def test_hard_limit_with_original_ties(k, ties):
    r = runner(k, ties)
    scores = r.measure(Y)[0]
    for key in KEYS[:2]:
        loss = r.loss(torch.tensor(Y), objective=key, temperature=1e-7)
        assert loss.item() == pytest.approx(1 - scores[key], abs=1e-13)


def test_shared_ties_are_not_independent():
    x = np.eye(4)
    r = runner(1, x=x)
    y = torch.tensor(x, requires_grad=True)
    assert r.measure(x)[0] == dict(trustworthiness=1.0, continuity=1.0)
    for key in KEYS:
        value = r.loss(y, objective=key, temperature=1e-5)
        assert value.item() == pytest.approx(0.5, abs=1e-12)
        value.backward()
        assert torch.isfinite(y.grad).all()


def test_full_boundary_tie_reordering_and_duplicates():
    perm = [1, 4, 0, 2, 6, 3, 7, 5]
    y = torch.tensor(Y)
    y[2] = y[3]
    y.requires_grad_()
    for x in [X, np.zeros_like(X)]:
        value = runner(x=x).loss(y)
        torch.testing.assert_close(value, runner(x=x[perm]).loss(y[perm]))
        value.backward()
        assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("key", KEYS)
def test_history_default_and_rescore(key):
    r = runner()
    y = Y.copy()
    final, h = r.optimize(y, objective=key, steps=15, lr=0.02, return_history=True)
    np.testing.assert_array_equal(y, Y)
    selected = KEYS[:2] if key == "mean" else (key,)
    assert set(h) == {"loss", *("soft_" + s for s in selected)}
    assert len(h["loss"]) == 16
    assert h["loss"][-1] < h["loss"][0]
    np.testing.assert_allclose(
        1 - np.mean([h["soft_" + s] for s in selected], axis=0), h["loss"]
    )
    assert h["loss"][-1] == pytest.approx(
        r.loss(torch.tensor(final), objective=key, temperature=0.05).item()
    )
    if key == "mean":
        np.testing.assert_allclose(final, r.optimize(y, steps=15, lr=0.02))
    assert set(r.measure(final)[0]) == set(KEYS[:2])
    fresh = pickle.loads(pickle.dumps(r))
    assert not hasattr(fresh, "_rank_target")
    with torch.inference_mode():
        fresh.loss(torch.tensor(final))
    fresh.loss(torch.tensor(final, requires_grad=True)).backward()


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, False, "1", 1e-320])
def test_temperature(bad):
    with pytest.raises((ValueError, TypeError), match="temperature"):
        runner().loss(torch.tensor(Y), temperature=bad)


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    y = torch.tensor(Y)
    call = getattr(runner(), method)
    with pytest.raises(ValueError, match="objective"):
        call(y, objective="all")
    with pytest.raises(ValueError, match="label"):
        call(y, label=np.arange(len(X)))
    with pytest.raises(ValueError, match="only available for tnc"):
        getattr(ZADU([make_spec("stress")], X), method)(y, temperature=0.1)
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(torch.zeros_like(y))


def test_geodesic_limit():
    x = np.array(
        [[0, 0], [20, 5], [45, -4], [70, 20], [80, 40], [-50, 0], [23, 40], [-3, 0]],
        float,
    )
    r = runner(x=x, geodesic=True)
    scores = r.measure(Y)[0]
    for key in KEYS[:2]:
        assert 1 - r.loss(
            torch.tensor(Y), objective=key, temperature=1e-7
        ).item() == pytest.approx(scores[key])


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    r = runner()
    value = r.loss(y)
    assert value.device == y.device and value.dtype == y.dtype
    value.backward()
    ref = torch.tensor(Y, requires_grad=True)
    expected = r.loss(ref)
    expected.backward()
    torch.testing.assert_close(y.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)
    assert value.item() == pytest.approx(expected.item(), abs=2e-6)
    np.testing.assert_allclose(
        r.optimize(y, steps=2), r.optimize(y.detach().cpu().numpy(), steps=2)
    )


@pytest.mark.parametrize("k", [1, 6, 11])
@pytest.mark.parametrize("tau", [1e-6, 0.05, 1e3])
def test_constant_mass(k, tau):
    from zadu._rank_loss import _soft_top_k

    # A boundary tie spans ranks 5..7. The anchor stays out even if some
    # candidates coincide with it.
    z = np.array([0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0])
    z -= (z[k] + z[k + 1]) / 2
    fast = np.abs(z).max() < 300 * tau
    odds = np.exp(-z / tau) if fast else np.zeros(len(z))
    out = np.zeros(len(z))
    _soft_top_k(z, odds, k, 0, tau, fast, out)
    assert out[0] == 0.0
    assert out.sum() == pytest.approx(k, abs=1e-12, rel=0)
    assert (np.diff(out[1:]) <= 0).all()


def test_default_k_and_smallest_neighborhood():
    x = np.arange(22, dtype=float)[:, None]
    y = torch.tensor(np.random.default_rng(42).standard_normal((22, 2)))
    value = ZADU([make_spec("tnc")], x).loss(y)
    assert value.item() == pytest.approx(reference(x, y.numpy(), 20, 0.05).mean())
    assert runner(1, x=x[:3]).loss(y[:3]).item() == pytest.approx(
        reference(x[:3], y[:3].numpy(), 1, 0.05).mean()
    )
