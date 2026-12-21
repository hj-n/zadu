"""Full-pair Spearman loss, including average ties and RMS differentiation."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .srho_loss_reference import dense_loss

torch = pytest.importorskip("torch")
X = np.array([[0, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [2, 2], [3, 0], [0, -1]], float)
Y = np.random.default_rng(42).standard_normal((len(X), 2))


def runner(x=X, **kwargs):
    return ZADU([make_spec("srho")], x, **kwargs)


@pytest.mark.parametrize("tau", [0.002, 0.02, 0.05, 0.1, 0.73, 4.0])
@pytest.mark.parametrize("projection", [X, Y, np.round(Y)])
def test_against_all_comparisons(tau, projection):
    result = runner().loss(torch.tensor(projection), temperature=tau)
    assert result.item() == pytest.approx(dense_loss(X, projection, tau), abs=3e-15)


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.3, 10.0])
def test_gradient_against_dense_central_difference(tau):
    y = torch.tensor(Y, requires_grad=True)
    runner().loss(y, temperature=tau).backward()
    expected = np.empty_like(Y)
    for index in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[index] = 1e-6
        expected[index] = (dense_loss(X, Y + h, tau) - dense_loss(X, Y - h, tau)) / 2e-6
    np.testing.assert_allclose(y.grad.numpy(), expected, atol=1e-9, rtol=1e-7)
    assert np.linalg.norm(expected) > 0.01


def test_ties_and_zero_distances_commute_with_permutation():
    order = np.array([3, 0, 1, 4, 6, 2, 5, 7])
    y = torch.tensor(np.round(Y), requires_grad=True)
    z = y[order].detach().requires_grad_()
    a = runner().loss(y, temperature=0.3)
    b = runner(X[order]).loss(z, temperature=0.3)
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(y.grad[order], z.grad)
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("projection", [X, np.round(Y), Y])
def test_cold_limit_recovers_exact_average_ranks(projection):
    r = runner()
    exact = r.measure(projection)[0]["spearman_rho"]
    loss = r.loss(torch.tensor(projection), temperature=1e-8)
    assert 1 - loss.item() == pytest.approx(exact, abs=1e-14)


def test_separated_distances_can_have_zero_gradient_at_the_wrong_order():
    r = runner(np.array([[0.0], [1.0], [3.0]]))
    y = torch.tensor([[0.0], [3.0], [1.0]], requires_grad=True)
    loss = r.loss(y)
    loss.backward()
    assert loss.item() == pytest.approx(2)
    assert torch.count_nonzero(y.grad) == 0


@pytest.mark.parametrize("factor", [2.0**-600, 1.0, 2.0**600])
def test_invariant_scale_and_translation(factor):
    y = torch.tensor(Y, requires_grad=True)
    z = torch.tensor((Y + 3.0) * factor, requires_grad=True)
    a = runner().loss(y)
    b = runner(X * factor).loss(z)
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(y.grad, z.grad * factor)
    assert abs(float((y.detach() * y.grad).sum())) < 1e-14
    assert torch.max(y.grad.sum(0).abs()) < 1e-14


def test_geodesic():
    x = Y / 4
    lon, lat = x.T
    xyz = np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )
    loss = runner(x, geodesic=True).loss(torch.tensor(X))
    assert loss.item() == pytest.approx(dense_loss(xyz, X, 0.05), abs=1e-14)


def test_history_and_target_reuse():
    r = runner()
    y = torch.tensor(Y, requires_grad=True)
    with torch.inference_mode():
        start = r.loss(y)
    cached = r._srho_target
    assert torch.autograd.gradcheck(r.loss, (y,))
    z, h = r.optimize(init=y, steps=6, lr=0.01, return_history=True)
    assert set(h) == {"loss", "soft_spearman_rho"}
    assert len(h["loss"]) == 7
    np.testing.assert_allclose(h["soft_spearman_rho"], 1 - np.array(h["loss"]))
    assert start.item() == pytest.approx(h["loss"][0])
    assert h["loss"][-1] == pytest.approx(dense_loss(X, z, 0.05))
    assert h["loss"][-1] < start.item()
    r.loss(y, temperature=0.2)
    assert r._srho_target is cached
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_srho_target")


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    ref = y.detach().cpu().double().requires_grad_()
    a = runner().loss(y)
    b = runner().loss(ref)
    a.backward()
    b.backward()
    assert a.device == y.device and a.dtype == y.dtype
    torch.testing.assert_close(a.cpu(), b.float())
    torch.testing.assert_close(y.grad.cpu(), ref.grad.float())


@pytest.mark.parametrize("tau", [0, -1.0, np.inf, np.nan, 1e-320, True, "0.05"])
def test_bad_temperature(tau):
    with pytest.raises((ValueError, TypeError), match="temperature"):
        runner().loss(torch.tensor(Y), temperature=tau)


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_invalid_arguments(method):
    f = getattr(runner(), method)
    with pytest.raises(ValueError, match="label"):
        f(torch.tensor(Y), label=np.arange(len(X)))
    with pytest.raises(ValueError, match="objective"):
        f(torch.tensor(Y), objective="mean")


@pytest.mark.parametrize(
    "x,y", [(np.eye(8), Y), (X, np.eye(8)), (X, Y * 0), (X * 0, Y)]
)
def test_constant_distances(x, y):
    with pytest.raises(ValueError, match=r"constant|collapsed"):
        runner(x).loss(torch.tensor(y))


def test_two_rows():
    with pytest.raises(ValueError, match=r"three|3"):
        runner(X[:2]).loss(torch.tensor(Y[:2]))


def test_clipping_boundaries_and_disjoint_windows():
    from zadu._srho_loss import _pullback, _ranks

    d = np.array([0.0, 0.25, 0.5, 0.5, 0.75, 4.0, 5.0, 5.25])
    differences = d[:, None] - d[None, :]
    active = np.abs(differences) < 0.5
    upstream = np.arange(len(d), dtype=float) ** 2
    expected = (active.sum(axis=1) * upstream - active @ upstream) / 0.5
    np.testing.assert_array_equal(_pullback(d, 0.5, upstream), expected)
    np.testing.assert_array_equal(
        _ranks(d, 0.5), np.clip(differences / 0.5, -1, 1).sum(axis=1)
    )
