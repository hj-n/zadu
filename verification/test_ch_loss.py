"""Caliński-Harabasz refinement, independent gradients and score history."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .ch_reference import reference
from .checks import DATA, read

torch = pytest.importorskip("torch")
KEY = "calinski_harabasz"
CASES = [c for c in read("fixtures/ivm.json") if KEY in c["expected"]]


def runner_for(n):
    return ZADU([make_spec("ivm", measure=KEY)], np.zeros((n, 2)))


def from_score(score, label):
    n, k = len(label), len(np.unique(label))
    factor = (n - k) / (k - 1)
    return factor / (factor + score)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    label = data["labels"]
    r = runner_for(len(y))
    loss = r.loss(y, label=label)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert loss.item() == pytest.approx(
        from_score(case["expected"][KEY], label), rel=0, abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()
    _, h = r.optimize(init=y, label=label, steps=1, lr=1e-3, return_history=True)
    assert h[KEY][0] == pytest.approx(case["expected"][KEY], abs=1e-14, rel=0)


def test_values_gradients_and_invariances():
    y = np.random.default_rng(42).standard_normal((9, 2))
    labels = np.array([-1, -1, 0, 1, 1, 2, 2, 2, 2])
    r = runner_for(len(y))
    points = torch.tensor(y, requires_grad=True)
    expected, grad = reference(y, labels)
    loss = r.loss(points, label=labels)
    loss.backward()
    actual = points.grad.numpy()
    assert loss.item() == pytest.approx(expected, abs=1e-14, rel=0)
    np.testing.assert_allclose(actual, grad, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=1e-14)
    assert abs((actual * y).sum()) < 1e-14

    def objective(t):
        return r.loss(t, label=labels)

    assert torch.autograd.gradcheck(objective, (points,), atol=1e-8, rtol=1e-6)
    assert torch.autograd.gradgradcheck(objective, (points,))
    numerical = np.zeros_like(y)
    for index in np.ndindex(y.shape):
        h = np.zeros_like(y)
        h[index] = 1e-5
        plus = from_score(r.measure(y + h, labels)[0][KEY], labels)
        minus = from_score(r.measure(y - h, labels)[0][KEY], labels)
        numerical[index] = (plus - minus) / 2e-5
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-9)
    order = np.random.default_rng(1).permutation(len(y))
    rotation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    moved = torch.tensor(5 * y[order] @ rotation + 7, requires_grad=True)
    other = r.loss(moved, label=labels[order])
    other.backward()
    torch.testing.assert_close(other, loss, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        moved.grad.numpy() * 5, grad[order] @ rotation, atol=1e-14, rtol=0
    )


def test_same_centers_stationary_and_label_replacement():
    y = torch.tensor(
        [[-1.0], [1.0], [-2.0], [2.0]], dtype=torch.float64, requires_grad=True
    )
    labels = ["a", "a", "b", "b"]
    r = runner_for(4)
    loss = r.loss(y, label=labels)
    loss.backward()
    assert loss.item() == 1 and not y.grad.any()
    assert r.loss(y, label=["a", "b", "a", "b"]).item() < 1
    final, h = r.optimize(init=y, label=labels, steps=4, return_history=True)
    np.testing.assert_array_equal(y.detach().numpy(), final)
    assert h[KEY] == [0] * 5 and h["loss"] == [1] * 5


@pytest.mark.parametrize("values", [[0.1] * 6, [0.1] * 3 + [0.9] * 3])
def test_zero_within_scatter(values):
    y = torch.tensor(values, dtype=torch.float64)[:, None]
    labels = [0, 0, 0, 1, 1, 1]
    r = runner_for(6)
    with pytest.raises(ValueError, match=r"collapsed|within-class"):
        r.loss(y, label=labels)
    with pytest.raises(ValueError, match=r"collapsed|within-class"):
        r.optimize(init=y, label=labels, steps=1)


def test_near_collapse_exact_score_and_nonzero_gradient():
    y = np.array([0.0, 1e-140, 1.0])[:, None]
    labels = [0, 0, 1]
    t = torch.tensor(y, requires_grad=True)
    r = runner_for(3)
    loss = r.loss(t, label=labels)
    loss.backward()
    assert loss.item() == pytest.approx(0.75e-280, rel=1e-14, abs=0)
    assert t.grad[1, 0].item() == pytest.approx(1.5e-140, rel=1e-14, abs=0)
    _, h = r.optimize(init=y, label=labels, steps=1, lr=1e-12, return_history=True)
    assert h[KEY][0] == pytest.approx(r.measure(y, labels)[0][KEY], rel=1e-14)


def test_score_history_preserves_between_scatter_near_zero():
    y = np.array([-1.0, 1.0, -1.0 + 2.0**-36, 1.0 + 2.0**-36])[:, None]
    labels = [0, 0, 1, 1]
    r = runner_for(4)
    _, h = r.optimize(init=y, label=labels, steps=1, return_history=True)
    assert h["loss"][0] == 1
    assert h[KEY][0] > 0
    assert h[KEY][0] == pytest.approx(r.measure(y, labels)[0][KEY], abs=0, rel=1e-14)


def test_underflow_is_not_exact_collapse():
    y = torch.tensor([[0.0], [1e-250], [1.0]], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="underflow"):
        runner_for(3).loss(y, label=[0, 0, 1])


@pytest.mark.parametrize("scale", [2.0**900, 1.0, 2.0**-900])
def test_extreme_units(scale):
    y = np.array([0.0, 8.0, 2.0])[:, None]
    labels = np.array([1, 1, 2])
    v, g = reference(y, labels)
    t = torch.tensor((y + 1e10) * scale, requires_grad=True)
    loss = runner_for(3).loss(t, label=labels)
    loss.backward()
    assert loss.item() == pytest.approx(v, rel=1e-14)
    np.testing.assert_allclose(t.grad.numpy() * scale, g, atol=1e-14, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_encoder_with_duplicates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [1.0, 3.0]], device=device
    )
    weight = torch.eye(2, device=device, requires_grad=True)
    labels = torch.tensor([0, 1, 1, 2, 2], device=device)
    value, grad = reference(points.cpu().numpy(), labels.cpu().numpy())
    loss = runner_for(5).loss(points @ weight, label=labels)
    assert loss.device == points.device and loss.dtype == points.dtype
    assert loss.item() == pytest.approx(value, abs=1e-6)
    loss.backward()
    np.testing.assert_allclose(
        weight.grad.cpu().numpy(), points.cpu().numpy().T @ grad, atol=1e-6
    )


def test_optimization_history():
    y = np.random.default_rng(31).standard_normal((8, 2))
    saved = y.copy()
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2])
    r = runner_for(len(y))
    with torch.inference_mode():
        final, h = r.optimize(init=y, label=labels, steps=30, return_history=True)
    np.testing.assert_array_equal(y, saved)
    np.testing.assert_array_equal(final, r.optimize(init=y, label=labels, steps=30))
    assert set(h) == {"loss", KEY} and len(h[KEY]) == 31
    np.testing.assert_allclose(
        h["loss"], from_score(np.array(h[KEY]), labels), rtol=1e-13, atol=0
    )
    for i, layout in [(0, y), (-1, final)]:
        assert h[KEY][i] == pytest.approx(r.measure(layout, labels)[0][KEY], rel=1e-13)
    assert h[KEY][-1] > h[KEY][0]


@pytest.mark.parametrize(
    "label", [None, [1, 1, 1], [0, 1, 2], [0, 1], [0, 1, np.nan], [[1], [1], [2]]]
)
def test_bad_labels(label):
    r = runner_for(3)
    y = torch.arange(3.0)[:, None]
    with pytest.raises(ValueError):
        r.loss(y, label=label)
    with pytest.raises(ValueError):
        r.optimize(init=y, label=label, steps=1)
