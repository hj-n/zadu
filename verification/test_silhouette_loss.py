"""Fixed-label Silhouette, including its non-smooth and degenerate cases."""

import numpy as np
import pytest

from zadu import ZADU, make_spec

from .checks import DATA, read
from .silhouette_reference import reference

torch = pytest.importorskip("torch")
CASES = [c for c in read("fixtures/ivm.json") if "silhouette" in c["expected"]]


def runner_for(n, **kwargs):
    # The input geometry is immaterial, including if all input rows coincide.
    return ZADU([make_spec("ivm")], np.zeros((n, 2)), **kwargs)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_scoring_fixtures(case):
    data = DATA[case["dataset"]]
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    label = data["labels"]
    r = runner_for(len(y))
    loss = r.loss(y, label=label)
    assert loss.ndim == 0 and loss.dtype == y.dtype
    assert 1 - loss.item() == pytest.approx(
        case["expected"]["silhouette"], rel=0, abs=1e-14
    )
    assert 1 - loss.item() == pytest.approx(
        r.measure(y.detach().numpy(), label)[0]["silhouette"], rel=0, abs=1e-14
    )
    loss.backward()
    assert torch.isfinite(y.grad).all()


def test_formula_and_gradients():
    y = np.random.default_rng(42).standard_normal((9, 2))
    labels = np.array([-1, -1, 0, 1, 1, 2, 2, 2, 2])
    r = runner_for(len(y))
    points = torch.tensor(y, requires_grad=True)
    score, expected = reference(y, labels)
    loss = r.loss(points, label=labels)
    loss.backward()
    actual = points.grad.numpy()
    assert loss.item() == pytest.approx(1 - score, abs=1e-14, rel=0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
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
        plus = r.measure(y + h, labels)[0]["silhouette"]
        minus = r.measure(y - h, labels)[0]["silhouette"]
        numerical[index] = (minus - plus) / 2e-5
    np.testing.assert_allclose(actual, numerical, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "values,labels",
    [
        ([0.0, 2.0, -2.0, 4.0], [0, 0, 1, 2]),
        ([0.0, 1.0, -2.0, 2.0, 2.0], [0, 0, 1, 2, 2]),
        ([0.0, 0.0, 0.0, 2.0, 2.0], [0, 0, 1, 2, 2]),
        ([1.0, 1.0, 1.0], [0, 0, 1]),
        ([1.0, 1.0, 3.0, 3.0], [0, 0, 1, 1]),
    ],
)
def test_kinks_and_permutations(values, labels):
    y = np.asarray(values)[:, None]
    labels = np.asarray(labels)
    r = runner_for(len(y))
    score, grad = reference(y, labels)
    for order in [np.arange(len(y)), np.random.default_rng(7).permutation(len(y))]:
        t = torch.tensor(y[order], requires_grad=True)
        loss = r.loss(t, label=labels[order])
        loss.backward()
        assert 1 - loss.item() == pytest.approx(score, abs=1e-14)
        np.testing.assert_allclose(t.grad.numpy(), grad[order], atol=1e-14, rtol=0)


def test_equal_positive_means_are_active():
    # Both class-0 rows have a=b=2. The singletons score zero but are
    # the respective rivals and receive gradients through the two rows.
    y = torch.tensor(
        [[0.0], [2.0], [-2.0], [4.0]], dtype=torch.float64, requires_grad=True
    )
    label = ["A", "A", "B", "C"]
    r = runner_for(4)
    loss = r.loss(y, label=label)
    loss.backward()
    assert loss.item() == 1
    assert y.grad[2, 0].item() == pytest.approx(1 / 8)
    for h in (1e-6, -1e-6):
        moved = y.detach().clone()
        moved[2, 0] += h
        assert (r.loss(moved, label=label).item() - 1) / h == pytest.approx(
            1 / 8, abs=1e-7
        )


def test_one_sided_rival_tie():
    # At zero the two singleton rivals are equally close to row zero.
    t = torch.tensor(
        [[0.0], [1.0], [-2.0], [2.0]], dtype=torch.float64, requires_grad=True
    )
    label = [0, 0, 1, 2]
    r = runner_for(4)
    loss = r.loss(t, label=label)
    loss.backward()
    slopes = []
    for h in (1e-6, -1e-6):
        moved = t.detach().clone()
        moved[0, 0] += h
        slopes.append((r.loss(moved, label=label).item() - loss.item()) / h)
    assert abs(slopes[0] - slopes[1]) > 0.1
    assert np.mean(slopes) == pytest.approx(t.grad[0, 0].item(), abs=1e-6)


@pytest.mark.parametrize("scale", [2.0**900, 1.0, 2.0**-900])
def test_extreme_units(scale):
    y = np.array([0.0, 8.0, 2.0])[:, None]
    t = torch.tensor((y + 1e10) * scale, requires_grad=True)
    labels = np.array([-1, -1, 1])
    score, grad = reference(y, labels)
    loss = runner_for(3).loss(t, label=labels)
    loss.backward()
    assert 1 - loss.item() == pytest.approx(score, abs=1e-14)
    np.testing.assert_allclose(t.grad.numpy() * scale, grad, atol=1e-14, rtol=0)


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
    score, grad = reference(points.cpu().numpy(), labels.cpu().numpy())
    loss = runner_for(5).loss(points @ weight, label=labels)
    assert loss.device == points.device and loss.dtype == points.dtype
    assert loss.item() == pytest.approx(1 - score, abs=1e-6)
    loss.backward()
    np.testing.assert_allclose(
        weight.grad.cpu().numpy(), points.cpu().numpy().T @ grad, atol=1e-6
    )


def test_label_reuse_history_and_constant_input():
    y = np.array([[0.0], [1.0], [2.0], [3.0]])
    saved = y.copy()
    r = runner_for(4)
    labels = np.array(["a", "b", "a", "b"])
    for current in (labels, ["x", "x", "y", "y"], labels):
        loss = r.loss(torch.tensor(y), label=current)
        assert 1 - loss.item() == pytest.approx(
            r.measure(y, label=current)[0]["silhouette"]
        )
    with torch.inference_mode():
        final, h = r.optimize(
            init=y, label=labels, steps=50, lr=0.1, return_history=True
        )
    np.testing.assert_array_equal(y, saved)
    assert set(h) == {"loss", "silhouette"} and len(h["loss"]) == 51
    np.testing.assert_allclose(h["silhouette"], 1 - np.asarray(h["loss"]))
    assert h["silhouette"][0] == pytest.approx(-0.25)
    assert h["silhouette"][-1] == pytest.approx(
        r.measure(final, labels)[0]["silhouette"]
    )
    assert h["silhouette"][-1] > h["silhouette"][0]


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


def test_scope():
    y = torch.arange(4.0)[:, None]
    labels = [0, 0, 1, 1]
    name = "davies_bouldin"
    r = ZADU([make_spec("ivm", measure=name)], y.numpy())
    assert name in r.measure(y.numpy(), labels)[0]
    with pytest.raises(NotImplementedError, match="silhouette"):
        r.loss(y, label=labels)
    with pytest.raises(NotImplementedError, match="silhouette"):
        r.optimize(label=labels)
    with pytest.raises(ValueError, match="label"):
        ZADU([make_spec("pr")], y.numpy()).loss(y, label=labels)


def test_mixed_exponents_and_close_pairs():
    labels = [0, 0, 1, 2]
    r = runner_for(4)
    for small, big in [(np.nextafter(0.0, 1.0), np.finfo(float).max), (1e-250, 1e250)]:
        y = torch.tensor(
            [[0.0], [small], [4 * small], [big]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = r.loss(y, label=labels)
        assert 1 - loss.item() == pytest.approx(17 / 48, abs=1e-14)
        if small == 1e-250:
            loss.backward()
            # The far-away singleton is never competitive. Scale the
            # other three coordinates back to ordinary units for comparison.
            _, grad = reference(
                np.array([[0.0], [1.0], [4.0], [10.0]]), np.asarray(labels)
            )
            np.testing.assert_allclose(y.grad.numpy() * small, grad, atol=1e-14, rtol=0)


def test_wide_distances_both_signs():
    big = np.finfo(float).max
    y = np.array([[-big], [big], [1e-275], [big / 2]])
    label = [0, 0, 1, 1]
    expected = runner_for(4).measure(y, label)[0]["silhouette"]
    loss = runner_for(4).loss(torch.tensor(y), label=label)
    assert 1 - loss.item() == pytest.approx(expected, abs=1e-14)
