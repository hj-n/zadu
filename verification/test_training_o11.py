"""CPU training equivalence for planar coordinates and mutable label inputs."""

import pickle

import numpy as np
import pytest

from zadu import ZADU, _pair_cpu, _proc_loss, make_spec
from zadu._pair_loss import _projection_unit
from zadu._training_labels import partition

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("d,k,n", [(3, 9, 131), (15, 8, 519), (7, 12, 201)])
def test_planar_procrustes_matches_svd(monkeypatch, d, k, n):
    rng = np.random.default_rng(411)
    runner = ZADU([make_spec("proc", k=k)], rng.normal(size=(n, d)))
    y = torch.tensor(rng.normal(size=(2, n))).T.requires_grad_()

    def evaluate():
        value = runner.loss(y)
        return value, torch.autograd.grad(1.7 * value, y)[0]

    with monkeypatch.context() as m:
        m.setattr(
            _proc_loss, "_fit", lambda *args: pytest.fail("unexpected SVD fallback")
        )
        actual = evaluate()
    monkeypatch.setattr(_proc_loss, "eligible", lambda _: False)
    for a, b in zip(actual, evaluate(), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-11, atol=2e-13)


@pytest.mark.parametrize("mode", ["congruent", "rank_one", "collapsed"])
def test_planar_procrustes_uses_partial_polar_when_needed(mode):
    rng = np.random.default_rng(411)
    x = rng.normal(size=(173, 2))
    runner = ZADU([make_spec("proc", k=8)], x)
    y = torch.tensor(x)
    if mode == "rank_one":
        y[:, 1] = 0.0
    if mode == "collapsed":
        y.zero_()
    value = runner.loss(y.requires_grad_())
    assert "FirstOrder" not in type(value.grad_fn).__name__
    value.backward()
    assert torch.isfinite(y.grad).all()
    if mode == "congruent":
        assert value.item() < 1e-27


@pytest.mark.parametrize("direction", ["mean", "trustworthiness", "continuity"])
@pytest.mark.parametrize("tau", [0.02, 0.1])
def test_label_dsc_moving_centers_and_second_derivative(monkeypatch, direction, tau):
    n = 175
    rng = np.random.default_rng(187)
    x = rng.normal(size=(n, 4))
    labels = np.arange(n) % 5
    labels[-1] = 6
    y = torch.tensor(rng.normal(size=(n, 2)), requires_grad=True)
    spec = make_spec("l_tnc", cvm="dsc", dsc_scale="author")
    runner = ZADU([spec], x)

    def evaluate():
        loss = runner.loss(y, label=labels, objective=direction, temperature=tau)
        g = torch.autograd.grad(-0.4 * loss, y, retain_graph=True)[0]
        connected = torch.autograd.grad(loss, y, create_graph=True)[0]
        hv = torch.autograd.grad((connected * y.detach().roll(1, 0)).sum(), y)[0]
        return loss, g, hv

    actual = evaluate()
    assert "Streaming" in type(actual[0].grad_fn).__name__
    monkeypatch.setattr(_pair_cpu, "eligible", lambda _: False)
    for a, b in zip(actual, evaluate(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("metric", ["dsc", "l_tnc", "nh", "ca_tnc", "ivm"])
def test_cached_labels_are_value_snapshots(metric):
    rng = np.random.default_rng(567)
    n = 137
    label = torch.arange(n) % 4
    spec = make_spec(metric)
    x = rng.normal(size=(n, 4))
    runner = ZADU([spec], x)
    y = torch.tensor(rng.normal(size=(n, 2)), requires_grad=True)
    with torch.inference_mode():
        runner.loss(y, label=label)
    first = runner._training_labels
    saved = label.clone()
    value = runner.loss(y, label=label.numpy().copy())
    assert runner._training_labels is first
    label[::3] = 5
    new = runner.loss(y, label=label)
    assert runner._training_labels is not first
    for result, labels in ((value, saved), (new, label)):
        ref = ZADU([spec], x).loss(y, label=labels)
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(
            torch.autograd.grad(result, y)[0], torch.autograd.grad(ref, y)[0]
        )
    assert not hasattr(pickle.loads(pickle.dumps(runner)), "_training_labels")
    bad = label.double()
    bad[0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        runner.loss(y, label=bad)


def test_label_cache_skips_objects_and_rechecks_minimum():
    runner = ZADU([make_spec("nh")], np.arange(60).reshape(30, 2))
    partition(np.array(["a", "b"], dtype=object), 2, 2, runner)
    assert not hasattr(runner, "_training_labels")
    partition(np.zeros(30), 30, 1, runner)
    with pytest.raises(ValueError, match="distinct"):
        partition(np.zeros(30), 30, 2, runner)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_planar_scale_excludes_constant_axis(dtype):
    y = torch.zeros((2, 140), dtype=getattr(torch, dtype)).T
    y[:, 0] = 1e25
    y[42, 1] = -0.125
    assert _projection_unit(y, "test") == 0.125
    y[:, 1] = 0.0
    with pytest.raises(ValueError, match="collapsed"):
        _projection_unit(y, "test")
    assert _projection_unit(y, "test", allow_collapsed=True) == 1.0
