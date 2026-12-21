"""Soft-soft DSC and directly differentiated binary CH-A for Label T&C."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .l_tnc_loss_reference import losses

torch = pytest.importorskip("torch")
rng = np.random.default_rng(16)
X, Y = rng.normal(size=(12, 5)), rng.normal(size=(12, 2))
LABEL = np.array([0, 2, 1, 1, 0, 1, 2, 2, 2, 3, 2, 0])
DIRECTIONS = ("trustworthiness", "continuity", "mean")


def runner(tau, x=X, **params):
    return ZADU([make_spec("l_tnc", cvm="ch_a" if tau is None else "dsc", **params)], x)


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1, None])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_independent_values_and_derivatives(tau, direction):
    r = runner(tau)
    y = torch.tensor(Y, requires_grad=True)
    i = DIRECTIONS.index(direction)

    def reference(z):
        return losses(X, z, LABEL, tau)[i]

    value = r.loss(y, label=LABEL, temperature=tau, objective=direction)
    assert value.item() == pytest.approx(reference(Y), abs=1e-14)
    value.backward()
    expected = np.empty_like(Y)
    for index in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[index] = 1e-6
        expected[index] = (reference(Y + h) - reference(Y - h)) / 2e-6
    np.testing.assert_allclose(y.grad.numpy(), expected, rtol=1e-6, atol=1e-9)
    assert np.linalg.norm(expected) > 1e-4


@pytest.mark.parametrize("tau", [0.05, None])
def test_upstream_and_second_derivatives(tau):
    r = runner(tau)
    y = torch.tensor(Y, requires_grad=True)

    def objective(z):
        return 2.5 * r.loss(z, label=LABEL)

    assert torch.autograd.gradcheck(objective, (y,))
    assert torch.autograd.gradgradcheck(objective, (y,))


@pytest.mark.parametrize("tau", [0.02, 0.05, 0.1, None])
def test_identity_and_zero_subgradient(tau):
    x = torch.tensor(X, requires_grad=True)
    r = runner(tau)
    loss = r.loss(x, label=LABEL, temperature=tau)
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(x.grad) == 0
    final, h = r.optimize(
        init=x, steps=2, label=LABEL, temperature=tau, return_history=True
    )
    np.testing.assert_array_equal(final, X)
    assert h["loss"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("tau", [0.05, None])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_both_history_directions(tau, direction):
    r = runner(tau)
    with torch.inference_mode():
        z, h = r.optimize(
            init=Y,
            steps=4,
            lr=0.01,
            label=torch.tensor(LABEL),
            objective=direction,
            return_history=True,
        )
    prefix = "label_" if tau is None else "soft_label_"
    keys = [prefix + d for d in DIRECTIONS[:2]]
    assert set(h) == {"loss", *keys}
    for v in h.values():
        assert len(v) == 5
    i = DIRECTIONS.index(direction)
    for j, y in [(0, Y), (-1, z)]:
        expected = losses(X, y, LABEL, tau)
        assert h["loss"][j] == pytest.approx(expected[i], abs=1e-13)
        np.testing.assert_allclose(
            [h[k][j] for k in keys], 1 - expected[:2], atol=1e-13, rtol=0
        )
        if tau is None:
            exact = r.measure(y, label=LABEL)[0]
            np.testing.assert_allclose(
                [h[k][j] for k in keys], [exact[k] for k in keys], atol=1e-13, rtol=0
            )


@pytest.mark.parametrize("ties", ["strict", "first_label"])
def test_ties_on_both_sides(ties):
    x = np.array([0.0, 4.0, 5.0, 7.0])[:, None]
    labels = [0, 0, 1, 1]
    r = runner(0.05, x, tie_method=ties)
    assert r.loss(torch.tensor(x), label=labels).item() == 0
    y = torch.tensor([[0.0], [1.0], [5.0], [6.0]])
    assert r.loss(
        y, label=labels, objective="continuity", temperature=1e-4
    ).item() == pytest.approx(0.125)
    score = r.measure(y.numpy(), label=labels)[0]["label_continuity"]
    assert score == (0.75 if ties == "strict" else 1.0)


def test_author_doubles_penalty_without_clipping():
    x = np.array([-6.0, -5.0, -4.0, 4.0, 5.0, 6.0])[:, None]
    y = np.array([-6.0, 1.0, 2.0, -2.0, -1.0, 6.0])[:, None]
    labels = np.repeat(["a", "b"], 3)
    r = runner(0.05, x, dsc_scale="author")
    _, h = r.optimize(
        init=y,
        steps=1,
        temperature=1e-5,
        label=labels,
        objective="trustworthiness",
        return_history=True,
    )
    assert h["soft_label_trustworthiness"][0] == pytest.approx(-1 / 3)
    assert h["soft_label_continuity"][0] == 1
    assert h["loss"][0] == pytest.approx(4 / 3)
    for direction in DIRECTIONS:
        opts = dict(label=LABEL, objective=direction)
        y = torch.tensor(Y, requires_grad=True)
        a = runner(0.05, dsc_scale="author").loss(y, **opts)
        b = runner(0.05, tie_method="first_label").loss(y, **opts)
        torch.testing.assert_close(a, 2 * b)
        torch.testing.assert_close(
            torch.autograd.grad(a, y)[0], 2 * torch.autograd.grad(b, y)[0]
        )


@pytest.mark.parametrize("tau", [0.05, None])
def test_cache_change_partition_pickle_and_inference(tau):
    r = runner(tau)
    y = torch.tensor(Y, requires_grad=True)
    with torch.inference_mode():
        v = r.loss(y, label=LABEL)
    cached = r._l_tnc_target
    assert v == r.loss(y, label=LABEL)
    r.loss(y, label=LABEL).backward()
    assert torch.isfinite(y.grad).all()
    assert cached is r._l_tnc_target
    assert not hasattr(pickle.loads(pickle.dumps(r)), "_l_tnc_target")
    labels = LABEL[::-1]
    b = r.loss(y, label=labels)
    assert b.item() == pytest.approx(losses(X, Y, labels, tau)[2])
    assert cached is not r._l_tnc_target
    if tau:
        assert r.loss(y, label=labels, temperature=0.2).item() == pytest.approx(
            losses(X, Y, labels, 0.2)[2]
        )


@pytest.mark.parametrize("tau", [0.05, None])
def test_permutation_and_units(tau):
    order = np.random.default_rng(5).permutation(len(Y))
    y = torch.tensor(Y, requires_grad=True)
    z = torch.tensor((Y[order] + 4) * 2.0**-600, requires_grad=True)
    a = runner(tau).loss(y, label=LABEL)
    b = runner(tau, X[order] * 2.0**600).loss(z, label=(-LABEL[order]).astype(str))
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(y.grad[order], z.grad * 2.0**-600)


@pytest.mark.parametrize("space", ["original", "embedding"])
@pytest.mark.parametrize("tau", [0.05, None])
def test_invalid_pair_reports_space_and_labels(space, tau):
    flat = (
        np.array([-1.0, 1.0, -1.0, 1.0, 7.0])[:, None]
        if tau is None
        else np.array([1.0, 1.0, 1.0, 1.0, 7.0])[:, None]
    )
    valid = np.array([0.0, 1.0, 2.0, 5.0, 7.0])[:, None]
    x, y = (flat, valid) if space == "original" else (valid, flat)
    with pytest.raises(ValueError, match=rf"{space}.*'u', 'v'"):
        runner(tau, x).loss(torch.tensor(y), label=["u", "u", "v", "v", "w"])


@pytest.mark.parametrize("extreme", [False, True])
def test_saturated_ch_a_with_nonzero_spread(extreme):
    x = np.array([[-1.0, 0.0], [1.0, 0.0], [-2.0, 0.0], [2.0, 0.0]])
    y = np.array([[-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [np.nextafter(1.0, 2.0), 0.0]])
    if extreme:
        y = np.array([[-1e200, 0.0], [-1e200, 0.0], [1e200, 0.0], [1e200, 1e-200]])
    z = torch.tensor(y, requires_grad=True)
    value = runner(None, x).loss(z, label=[0, 0, 1, 1], objective="continuity")
    assert value.item() == 1
    value.backward()
    assert torch.count_nonzero(z.grad) == 0


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("tau", [0.05, None])
def test_device(tau, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    z = y.detach().cpu().double().requires_grad_()
    r = runner(tau)
    a = r.loss(y, label=torch.tensor(LABEL, device=device))
    b = r.loss(z, label=LABEL)
    a.backward()
    b.backward()
    assert a.device == y.device and a.dtype == y.dtype
    torch.testing.assert_close(a.cpu(), b.float())
    torch.testing.assert_close(y.grad.cpu(), z.grad.float())


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_options(method):
    f = getattr(runner(0.05), method)
    y = torch.tensor(Y)
    for label in (None, LABEL[:3], np.zeros(len(Y)), LABEL[:, None]):
        with pytest.raises(ValueError, match=r"label|class"):
            f(y, label=label)
    with pytest.raises(ValueError, match="objective"):
        f(y, label=LABEL, objective="false")
    with pytest.raises(ValueError, match="temperature"):
        getattr(runner(None), method)(y, label=LABEL, temperature=0.05)
    for tau in (0, -1.0, np.inf, np.nan, True, "0.1", 1e-320):
        with pytest.raises((TypeError, ValueError), match="temperature"):
            f(y, label=LABEL, temperature=tau)
