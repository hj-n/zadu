"""Soft MRRE compared with a dense oracle and the unchanged hard evaluator."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .mrre_loss_reference import reference
from .mrre_witness import witness

torch = pytest.importorskip("torch")
KEYS = ("false", "missing", "mean")
NORMS = ("theoretical", "paper")
X = np.array([[0, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [2, 2], [3, 0], [0, -1]], float)
Y = np.random.default_rng(42).standard_normal((len(X), 2))


def runner(k=3, normalization="theoretical", x=X, **kwargs):
    return ZADU([make_spec("mrre", k=k, normalization=normalization)], x, **kwargs)


@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("k", [1, 3, 6, 7])
@pytest.mark.parametrize("tau", [0.002, 0.05, 1.0])
def test_oracle_and_cache(k, normalization, tau):
    r = runner(k, normalization)
    y = torch.tensor(Y, requires_grad=True)
    f, m = reference(X, Y, k, tau, normalization)
    for key, expected in [("missing", m), ("false", f), ("mean", (f + m) / 2)]:
        value = r.loss(y, objective=key, temperature=tau)
        assert value.item() == pytest.approx(expected, abs=3e-12, rel=0)
        if key == "missing":
            assert not r._rank_target.penalty.size
        value.backward()
        assert torch.isfinite(y.grad).all()
        y.grad = None
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_rank_target")


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("k,tau", [(3, 0.004), (3, 0.1), (7, 0.1)])
def test_gradient_and_invariance(key, k, tau):
    r = runner(k)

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


@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("normalization", NORMS)
def test_index_ties_in_original_and_hard_limit(k, normalization):
    r = runner(k, normalization)
    scores = r.measure(Y)[0]
    for key in KEYS[:2]:
        loss = r.loss(torch.tensor(Y), objective=key, temperature=1e-7)
        assert 1 - loss.item() == pytest.approx(scores["mrre_" + key], abs=1e-13)


@pytest.mark.parametrize("normalization", NORMS)
def test_witness(normalization):
    w = witness()
    r = runner(20, normalization, np.array(w["original"]))
    y = torch.tensor(w["projection"], dtype=torch.float64)
    score = 1 - r.loss(y, objective="false", temperature=1e-9).item()
    assert score == pytest.approx(r.measure(y.numpy())[0]["mrre_false"], abs=1e-12)
    if normalization == "paper":
        assert score < -0.011
    else:
        assert abs(score) < 1e-12


def test_tied_projection_does_not_inflate_the_first_rank_denominator():
    x = np.eye(101)
    r = runner(1, x=x)
    y = torch.tensor(x, requires_grad=True)
    assert r.measure(x)[0]["mrre_false"] == 1
    # Uniform weight on 1..100 gives mean displacement 49.5 at position 1.
    value = r.loss(y, objective="false")
    assert value.item() == pytest.approx(0.5, abs=1e-13)
    value.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("normalization", NORMS)
def test_only_neighbor(normalization):
    r = runner(1, normalization, X[:2])
    y = torch.tensor(Y[:2], requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0
    z, h = r.optimize(y, steps=2, return_history=True)
    np.testing.assert_array_equal(z, Y[:2])
    assert h["soft_mrre_false"] == h["soft_mrre_missing"] == [1.0] * 3


@pytest.mark.parametrize("key", KEYS)
def test_history_and_composition(key):
    r = runner()
    y = Y.copy()
    final, h = r.optimize(y, objective=key, steps=20, lr=0.02, return_history=True)
    np.testing.assert_array_equal(y, Y)
    selected = KEYS[:2] if key == "mean" else (key,)
    assert set(h) == {"loss", *("soft_mrre_" + s for s in selected)}
    assert len(h["loss"]) == 21 and h["loss"][-1] < h["loss"][0]
    np.testing.assert_allclose(
        1 - np.mean([h["soft_mrre_" + s] for s in selected], axis=0), h["loss"]
    )
    assert h["loss"][-1] == pytest.approx(
        r.loss(torch.tensor(final), objective=key, temperature=0.05).item()
    )
    if key == "mean":
        np.testing.assert_allclose(final, r.optimize(y, steps=20, lr=0.02))
    assert set(r.measure(final)[0]) == {"mrre_false", "mrre_missing"}


def test_default_and_geodesic():
    x = np.arange(44, dtype=float).reshape(22, 2)
    y = torch.tensor(np.random.default_rng(4).standard_normal((22, 2)))
    value = ZADU([make_spec("mrre")], x).loss(y)
    assert value.item() == pytest.approx(
        reference(x, y.numpy(), 20, 0.05, "theoretical").mean()
    )
    r = runner(x=x, geodesic=True)
    for key in KEYS[:2]:
        assert 1 - r.loss(y, objective=key, temperature=1e-8).item() == pytest.approx(
            r.measure(y.numpy())[0]["mrre_" + key]
        )


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    y = torch.tensor(Y)
    call = getattr(runner(), method)
    with pytest.raises(ValueError, match="objective"):
        call(y, objective="trustworthiness")
    with pytest.raises(ValueError, match="temperature"):
        call(y, temperature=-0.01)
    with pytest.raises(ValueError, match="label"):
        call(y, label=np.arange(len(X)))
    with pytest.raises(ValueError, match=r"collaps|coincide"):
        call(torch.zeros_like(y))


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device_with_repeated_points(device):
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


@pytest.mark.parametrize("n,k", [(2000, 7), (3000, 10), (5000, 1)])
def test_mass_with_thousands_of_equal_candidates(n, k):
    from zadu._rank_loss import _soft_top_k

    out = np.zeros(n)
    _soft_top_k(np.zeros(n), np.ones(n), k, 0, 0.05, True, out)
    assert out[0] == 0
    np.testing.assert_allclose(out[1:], k / (n - 1), rtol=1e-12, atol=0.0)
