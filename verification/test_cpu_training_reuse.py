"""Fresh derivatives, label replacement, corner cases and concurrent training."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from zadu import ZADU, _pair_cpu, make_spec

torch = pytest.importorskip("torch")


def example(metric, n):
    rng = np.random.default_rng(23)
    spec = (
        make_spec("ivm", measure="silhouette") if metric == "ivm" else make_spec(metric)
    )
    r = ZADU([spec], rng.normal(size=(n, 6)))
    y = torch.tensor(rng.normal(size=(n, 2)), requires_grad=True)
    label = np.arange(n) % 5
    label[2] = 9
    return r, y, label


@pytest.mark.parametrize("metric", ["ivm", "dsc"])
@pytest.mark.parametrize("n", [131, 519])
def test_class_kernels_match_graph_and_freeze_partition(monkeypatch, metric, n):
    r, y, labels = example(metric, n)
    direction = y.detach().roll(1, 0)
    saved = labels.copy()
    observed = r.loss(y, label=labels)
    assert "Streaming" in type(observed.grad_fn).__name__
    labels[3::4] = 7
    changed = r.loss(y, label=labels)

    def gradients(loss):
        (g,) = torch.autograd.grad(-0.7 * loss, y, retain_graph=True)
        (connected,) = torch.autograd.grad(loss, y, create_graph=True)
        (hv,) = torch.autograd.grad((connected * direction).sum(), y)
        return loss, g, hv

    first = gradients(observed)
    second = gradients(changed)
    monkeypatch.setattr(_pair_cpu, "eligible", lambda _: False)
    for actual, label in ((first, saved), (second, labels)):
        expected = gradients(r.loss(y, label=label))
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("metric", ["ivm", "dsc"])
def test_tied_rivals_and_identical_points_use_graph(metric):
    r, y, label = example(metric, 180)
    label[:] = np.arange(len(y)) % 3
    with torch.no_grad():
        y[:, 0] = torch.tensor(label) - 1
        y[:, 1] = 0
    loss = r.loss(y, label=label)
    assert "Streaming" not in type(loss.grad_fn).__name__
    loss.backward()
    assert torch.isfinite(y.grad).all()


def test_worker_results_are_independent_across_calls():
    pool = _pair_cpu.cpu_pool(4)
    assert pool is _pair_cpu.cpu_pool(2)
    assert _pair_cpu.cpu_pool(1) is None

    def execute(i):
        def bounds(start, end):
            return i, start, end

        return _pair_cpu.row_blocks(pool, 4, 20, bounds)

    with ThreadPoolExecutor(4) as callers:
        actual = list(callers.map(execute, range(16)))
    assert actual == [[(i, a, a + 5) for a in range(0, 20, 5)] for i in range(16)]


def test_worker_exception_does_not_leave_live_writes():
    done = Event()
    release = Event()

    def block(start, end):
        if start:
            release.set()
            raise ValueError("failed caller")
        assert release.wait(5)
        done.set()

    with pytest.raises(ValueError, match="failed caller"):
        _pair_cpu.row_blocks(_pair_cpu.cpu_pool(2), 2, 8, block)
    assert done.is_set()
