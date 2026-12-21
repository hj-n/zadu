"""Fixed-label Davies-Bouldin score, smooth derivatives and singular cases."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .db_reference import reference

torch = pytest.importorskip("torch")
KEY = "davies_bouldin"
CASES = [c for c in read("fixtures/ivm.json") if KEY in c["expected"]]


def runner_for(n, **params):
    return ZADU([make_spec("ivm", measure=KEY, **params)], np.zeros((n, 2)))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    d = DATA[case["dataset"]]
    r = ZADU([make_spec("ivm", **case["params"])], d["original"])
    t = torch.tensor(d["projection"], dtype=torch.float64, requires_grad=True)
    loss = r.loss(t, label=d["labels"])
    assert loss.ndim == 0 and loss.dtype == t.dtype
    assert loss.item() == pytest.approx(case["expected"][KEY], rel=1e-14, abs=0)
    loss.backward()
    assert torch.isfinite(t.grad).all()


@pytest.mark.parametrize("p,q", [(2, 1), (1, 2), (3.5, 1.5), (1.5, 0.5), (2, 0.01)])
def test_formula_gradients_and_order(p, q):
    y = np.random.default_rng(42).standard_normal((11, 2))
    labels = np.array([-1, -1, -1, 0, 1, 1, 1, 2, 2, 2, 2])
    r = runner_for(len(y), p=p, q=q)
    value, g = reference(y, labels, p, q)
    t = torch.tensor(y, requires_grad=True)

    def objective(t):
        return r.loss(t, label=labels)

    loss = objective(t)
    loss.backward()
    actual = t.grad.numpy()
    assert loss.item() == pytest.approx(value, rel=1e-13)
    np.testing.assert_allclose(actual, g, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-13)
    assert abs((actual * y).sum()) < 1e-13
    assert torch.autograd.gradcheck(objective, (t,), atol=1e-7, rtol=1e-6)
    assert torch.autograd.gradgradcheck(objective, (t,))
    numerical = np.zeros_like(y)
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-6
        numerical[index] = (
            r.measure(y + h, labels)[0][KEY] - r.measure(y - h, labels)[0][KEY]
        ) / 2e-6
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-8)
    order = np.random.default_rng(7).permutation(len(y))
    moved = torch.tensor(y[order] * 4 + 3, requires_grad=True)
    other = r.loss(moved, label=labels[order])
    other.backward()
    assert other.item() == pytest.approx(value, rel=1e-13)
    np.testing.assert_allclose(
        4 * moved.grad.numpy(), actual[order], atol=1e-13, rtol=1e-12
    )


def test_tied_worst_rivals_and_l1_zero_component():
    y = np.array(
        [[-4.0, 0.0], [-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0]]
    )
    label = np.repeat([0, 1, 2], 2)
    r = runner_for(6, p=1)
    value, grad = reference(y, label, p=1)
    t = torch.tensor(y, requires_grad=True)
    loss = r.loss(t, label=label)
    loss.backward()
    assert loss.item() == pytest.approx(value)
    np.testing.assert_allclose(t.grad.numpy(), grad, atol=1e-14, rtol=0)
    slopes = []
    for h in (1e-6, -1e-6):
        moved = y.copy()
        moved[2, 0] += h
        slopes.append((r.measure(moved, label)[0][KEY] - value) / h)
    assert abs(slopes[0] - slopes[1]) > 0.01
    assert np.mean(slopes) == pytest.approx(grad[2, 0], abs=1e-6)


def test_singular_q_still_scores():
    y = np.array([0.0, 2.0, 4.0, 10.0, 11.0, 12.0])[:, None]
    label = [0, 0, 0, 1, 1, 1]
    r = runner_for(6, q=0.5)
    assert r.measure(y, label)[0][KEY] == pytest.approx(4 / 27)
    with pytest.raises(ValueError, match="singular"):
        r.loss(torch.tensor(y), label=label)
    with pytest.raises(ValueError, match="singular"):
        r.optimize(init=y, label=label, steps=1)


@pytest.mark.parametrize("q", [0.5, 1, 2])
def test_singleton_and_collapsed_classes(q):
    y = np.array([0.1, 0.1, 0.1, 2.0, 4.0, 6.0, 8.0])[:, None]
    label = np.array([0, 0, 0, 1, 2, 2, 3])
    t = torch.tensor(y, requires_grad=True)
    r = runner_for(len(y), q=q)
    loss = r.loss(t, label=label)
    loss.backward()
    v, g = reference(y, label, q=q)
    assert loss.item() == pytest.approx(v)
    np.testing.assert_allclose(t.grad.numpy(), g, atol=1e-14, rtol=0)
    t = torch.tensor(
        [[0.0], [0.0], [1.0], [1.0]], dtype=torch.float64, requires_grad=True
    )
    loss = runner_for(4, q=q).loss(t, label=[0, 0, 1, 1])
    loss.backward()
    assert loss.item() == 0 and not t.grad.any()


@pytest.mark.parametrize("scale", [2.0**900, 1.0, 2.0**-900])
def test_units_and_translation(scale):
    y = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 7.0])[:, None]
    label = np.array([0, 0, 0, 1, 1, 2])
    t = torch.tensor((y + 2**52) * scale, requires_grad=True)
    v, g = reference(y, label)
    loss = runner_for(len(y)).loss(t, label=label)
    loss.backward()
    assert loss.item() == pytest.approx(v)
    np.testing.assert_allclose(t.grad.numpy() * scale, g, atol=1e-14, rtol=0)


def test_close_distinct_and_coincident_centers():
    r = runner_for(4)
    for y, labels in [
        ([0.0, 2.0, 1.0, 5.0], [0, 0, 1, 2]),
        ([0.0, 0.0, 0.0, 0.0], [0, 0, 1, 1]),
    ]:
        with pytest.raises(ValueError, match="coincident"):
            r.loss(torch.tensor(y)[:, None], label=labels)
    tiny = 2.0**-52
    y = torch.tensor([-1.0, 1.0, -1.0 + tiny, 1.0 + tiny], dtype=torch.float64)[:, None]
    assert r.loss(y, label=[0, 0, 1, 1]).item() == 2**53
    y = torch.tensor([0.0, 0.0, np.nextafter(0.0, 1.0)], dtype=torch.float64)[:, None]
    assert runner_for(3).loss(y, label=[0, 0, 1]).item() == 0


@pytest.mark.parametrize("p,q", [(1, np.nextafter(0.0, 1.0)), (1e300, 1e300)])
def test_extreme_exponents(p, q):
    t = torch.tensor(
        [[-3.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0], [3.0, 4.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r = runner_for(len(t), p=p, q=q)
    label = [-1] * 4 + [2]
    loss = r.loss(t, label=label)
    assert loss.item() == pytest.approx(
        r.measure(t.detach().numpy(), label)[0][KEY], abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(t.grad).all()


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_with_duplicates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [1.0, 3.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    labels = torch.tensor([0, 1, 1, 2, 2], device=device)
    v, g = reference(y.cpu().numpy(), labels.cpu().numpy())
    loss = runner_for(len(y)).loss(y @ weight, label=labels)
    assert loss.device == y.device and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(v, abs=1e-6)
    loss.backward()
    np.testing.assert_allclose(
        weight.grad.cpu().numpy(), y.cpu().numpy().T @ g, atol=1e-6
    )


def test_history_and_labels():
    y = np.random.default_rng(31).standard_normal((8, 2))
    saved = y.copy()
    labels = np.array(["a"] * 3 + ["b"] * 4 + ["c"])
    r = runner_for(8, p=1.5, q=0.5)
    with torch.inference_mode():
        final, h = r.optimize(init=y, label=labels, steps=30, return_history=True)
    np.testing.assert_array_equal(y, saved)
    np.testing.assert_array_equal(final, r.optimize(init=y, label=labels, steps=30))
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 31
    assert h["loss"] == h[KEY]
    for i, layout in [(0, y), (-1, final)]:
        assert h[KEY][i] == pytest.approx(r.measure(layout, labels)[0][KEY], rel=1e-12)
    assert h[KEY][-1] < h[KEY][0]
    with pytest.raises(ValueError, match="label"):
        r.optimize(init=y, steps=1)


def test_zero_scatter_with_extreme_separation_range():
    y = torch.tensor(
        [[0.0], [0.0], [1e-310], [1.0]], dtype=torch.float64, requires_grad=True
    )
    loss = runner_for(4).loss(y, label=[0, 0, 1, 2])
    loss.backward()
    assert loss.item() == 0 and not y.grad.any()


def test_near_centroid_is_not_a_singularity():
    # The middle member is 2**-54 from the exact center of this group.
    y = torch.tensor(
        [[-1.0], [3 * 2.0**-55], [1.0], [4.0]], dtype=torch.float64, requires_grad=True
    )
    labels = [0, 0, 0, 1]
    runner = runner_for(4, q=0.5)
    loss = runner.loss(y, label=labels)
    assert loss.item() == pytest.approx(
        runner.measure(y.detach().numpy(), labels)[0][KEY], abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all() and y.grad[1, 0] > 1e5
