"""CADI formula, analytic gradient, draw lifetime and coordinate refinement."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .cadi_reference import population, reference
from .checks import DATA, read

torch = pytest.importorskip("torch")
KEY = "class_angular_distortion_index"
MODES = ["uniform_triplets", "exact", "legacy"]
LABELS = np.array([4, -1, 4, 3, 5, 5, 4, 5, 3])
X, Y = (np.random.default_rng(dim).normal(size=(len(LABELS), dim)) for dim in (5, 2))


def runner(mode, x=X, **params):
    if mode != "exact":
        params.setdefault("random_seed", 42)
    return ZADU([make_spec("cadi", sampling=mode, **params)], x)


@pytest.mark.parametrize("case", read("fixtures/cadi.json"), ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    d = DATA[case["dataset"]]
    r = ZADU([make_spec("cadi", **case["params"])], d["original"])
    y = torch.tensor(d["projection"], dtype=torch.float64, requires_grad=True)
    labels = d["labels"]
    expected = case["expected"][KEY]
    assert r.measure(y.detach().numpy(), label=labels)[0][KEY] == pytest.approx(
        expected, abs=1e-14
    )
    if case["dataset"] == "cadi_zero_ray":
        with pytest.raises(ValueError, match="zero-length"):
            r.loss(y, label=labels)
        return
    loss = r.loss(y, label=labels)
    assert loss.ndim == 0 and loss.item() == pytest.approx(expected, abs=1e-14)
    loss.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("mode", MODES)
def test_gradient_and_invariances(mode):
    r = runner(mode)
    y = torch.tensor(Y, requires_grad=True)

    def objective(t):
        return r.loss(t, label=LABELS)

    loss = objective(y)
    loss.backward()
    g = y.grad.numpy()
    np.testing.assert_allclose(g.sum(0), 0, atol=1e-14)
    assert abs((g * Y).sum()) < 1e-14
    assert objective(3 * y.flip(1) + 2).item() == pytest.approx(loss.item(), abs=1e-14)
    assert torch.autograd.gradcheck(objective, (y,))
    assert torch.autograd.gradgradcheck(objective, (y,))
    if mode == "exact":
        value, grad = reference(X, Y, population(LABELS))
        assert loss.item() == pytest.approx(value, abs=1e-14)
        np.testing.assert_allclose(g, grad, atol=1e-14)
    if mode != "legacy":
        paper = runner(mode, scale="paper").loss(y, label=LABELS)
        assert paper.item() == 4 * loss.item()
        torch.testing.assert_close(torch.autograd.grad(paper, y)[0], 4 * y.grad)
    # Differentiate the independent public evaluation path.
    for index in np.ndindex(Y.shape):
        h = np.zeros_like(Y)
        h[index] = 1e-6
        a, b = [r.measure(Y + sign * h, label=LABELS)[0][KEY] for sign in (1, -1)]
        assert g[index] == pytest.approx((a - b) / 2e-6, abs=1e-9)


def test_checkpointed_blocks(monkeypatch):
    from zadu import _cadi_loss

    monkeypatch.setattr(_cadi_loss, "_BLOCK_SIZE", 12)
    y = torch.tensor(Y, requires_grad=True)
    loss = runner("exact").loss(y, label=LABELS)
    value, g = reference(X, Y, population(LABELS))
    assert loss.item() == pytest.approx(value, abs=1e-14)
    loss.backward()
    np.testing.assert_allclose(y.grad, g, atol=1e-14)


@pytest.mark.parametrize("mode", MODES)
def test_fixed_history(mode):
    r = runner(mode)
    initial = Y.copy()
    result, h = r.optimize(
        init=initial, label=LABELS, steps=12, lr=0.03, return_history=True
    )
    np.testing.assert_array_equal(initial, Y)
    assert len(h["loss"]) == 13 and h["loss"] == h[KEY]
    scores = [r.measure(z, label=LABELS)[0][KEY] for z in (Y, result)]
    np.testing.assert_allclose([h[KEY][0], h[KEY][-1]], scores, atol=1e-14, rtol=0)
    assert scores[-1] < scores[0]
    np.testing.assert_array_equal(
        result, r.optimize(init=Y, label=LABELS, steps=12, lr=0.03)
    )


@pytest.mark.parametrize("mode", ["legacy", "uniform_triplets"])
def test_generator_advances_once_per_optimization(mode):
    def stream():
        return runner(mode, n_triplets=31, random_seed=np.random.default_rng(42))

    a, b = stream(), stream()
    y, h = a.optimize(init=Y, label=LABELS, steps=6, return_history=True)
    assert h["loss"][-1] == pytest.approx(b.measure(y, label=LABELS)[0][KEY], abs=1e-14)
    for _ in range(2):
        value = a.loss(torch.tensor(Y), label=LABELS)
        assert value.item() == pytest.approx(
            b.measure(Y, label=LABELS)[0][KEY], abs=1e-14
        )


@pytest.mark.parametrize("mode", MODES)
def test_original_zero_rays_and_labels(mode):
    r = runner(mode, x=np.zeros_like(X))
    y = torch.tensor(Y, requires_grad=True)
    for labels in [LABELS, LABELS[::-1]]:
        assert r.loss(y, label=labels).item() == pytest.approx(
            r.measure(Y, label=labels)[0][KEY], abs=1e-14
        )
    assert np.isfinite(r.optimize(init=Y, label=LABELS, steps=2)).all()
    for labels in (None, LABELS[:-1], np.arange(len(Y)), np.zeros(len(Y))):
        with pytest.raises(ValueError):
            r.loss(y, label=labels)
    with pytest.raises(ValueError, match="zero-length"):
        runner(mode, x=X[:3]).optimize(
            init=[[0, 0], [0, 0], [2, 1]], label=[0, 1, 1], steps=1
        )


@pytest.mark.parametrize("mode", MODES)
def test_extreme_rays(mode):
    r = runner(mode, x=X[:3])
    for scale in [1e-180, 1e308]:
        y = torch.tensor(
            [[-scale, 0.0], [scale, scale], [0.0, scale]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = r.loss(y, label=[0, 1, 1])
        assert loss.item() == pytest.approx(
            r.measure(y.detach().numpy(), label=[0, 1, 1])[0][KEY], abs=1e-14
        )
        loss.backward()
        assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("mode", MODES)
def test_device(device, mode):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    r = runner(mode)
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    labels = torch.tensor(LABELS, device=device)
    value = r.loss(y, label=labels)
    assert value.device == y.device and value.dtype == y.dtype
    value.backward()
    ref = torch.tensor(Y, requires_grad=True)
    base = r.loss(ref, label=LABELS)
    base.backward()
    assert value.item() == pytest.approx(base.item(), abs=1e-6)
    np.testing.assert_allclose(y.grad.cpu(), ref.grad, atol=2e-6)
