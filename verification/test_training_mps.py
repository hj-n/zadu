"""Cross-check the optional Metal reductions against existing CPU objectives."""

import pickle
import platform

import numpy as np
import pytest

from zadu import ZADU, _rank_mps, _training_mps, make_spec

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64"
    or not torch.backends.mps.is_available()
    or not hasattr(torch.mps, "compile_shader"),
    reason="Metal shader compiler unavailable",
)

PAIR = ["stress", "sn_stress", "pr", "kl_div"]
RANK = ["tnc", "ca_tnc", "mrre", "lcmc", "nh", "nd"]


def example(metric, n=257, **params):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 6))
    # Duplicate original rows exercise rank ties across the kth boundary.
    x[:8] = x[0]
    if metric == "kl_div":
        params.update(method="tsne", perplexity=12, scale="none")
    if metric in RANK:
        params.setdefault("k", 5)
    y = torch.tensor(rng.normal(size=(n, 2)), dtype=torch.float32)
    y[8] = y[9]
    return ZADU([make_spec(metric, **params)], x), y


def check(runner, y, **kwargs):
    def run(points):
        points = points.detach().requires_grad_()
        loss = runner.loss(points, **kwargs)
        assert loss.device == points.device and loss.dtype == points.dtype
        (-2.5 * loss).backward()
        return loss.item(), points.grad.cpu()

    expected, gradient = run(y)
    actual, observed = run(y.to("mps"))
    assert actual == pytest.approx(expected, rel=1e-3, abs=1e-6)
    assert (gradient - observed).norm() <= 1e-6 + 1e-3 * gradient.norm()


def test_compile_metal():
    # A fallback must not silently turn the entire parity suite into CPU tests.
    assert _training_mps._library() is not None
    assert _rank_mps._library() is not None


@pytest.mark.parametrize("metric", PAIR + RANK)
def test_native_matches_cpu(metric, monkeypatch):
    from zadu import _kl_loss, _pair_loss, _rank_loss

    runner, y = example(metric)
    opts = dict(label=np.arange(len(y)) % 3) if metric in ("ca_tnc", "nh") else {}
    expected = runner.loss(y.requires_grad_(), **opts)
    expected.backward()

    def reject(*args, **kwargs):
        pytest.fail("unexpected graph or CPU fallback")

    monkeypatch.setattr(_pair_loss, "_torch_loss", reject)
    monkeypatch.setattr(_kl_loss, "_torch_loss", reject)
    monkeypatch.setattr(_rank_loss, "_first_order", reject)
    p = y.detach().to("mps").requires_grad_()
    with torch.inference_mode():
        first = runner.loss(p, **opts)
    actual = runner.loss(p, **opts)
    assert actual.item() == pytest.approx(first.item(), rel=1e-6)
    assert actual.item() == pytest.approx(expected.item(), rel=1e-3, abs=1e-6)
    actual.backward()
    assert (p.grad.cpu() - y.grad).norm() <= 1e-6 + 1e-3 * y.grad.norm()
    assert not any(
        key.startswith("_metal_") for key in vars(pickle.loads(pickle.dumps(runner)))
    )


@pytest.mark.parametrize("metric", RANK)
def test_directions_temperature_and_cache(metric):
    runner, y = example(metric, n=258)
    dirs = {
        "mrre": ["missing", "false", "mean"],
        "tnc": ["continuity", "trustworthiness", "mean"],
    }
    for index, tau in enumerate((0.02, 0.05, 0.1)):
        opts = dict(temperature=tau)
        if metric in ("ca_tnc", "nh"):
            opts["label"] = np.arange(len(y)) % (index + 2)
        opts["objective"] = dirs.get(
            "tnc" if metric == "ca_tnc" else metric, [None] * 3
        )[index]
        check(runner, y, **opts)


@pytest.mark.parametrize("metric", PAIR)
def test_second_order_rebuilds_graph(metric):
    runner, y = example(metric)
    p = y.to("mps").requires_grad_()
    # Use distinct points for Hessians of the Euclidean norm.
    with torch.no_grad():
        p[8, 0] += 1
    v = torch.randn_like(p)

    def derivatives():
        (grad,) = torch.autograd.grad(runner.loss(p), p, create_graph=True)
        return torch.autograd.grad((grad * v).sum(), p)[0]

    from unittest.mock import patch

    observed = derivatives()
    with patch.object(_training_mps, "inspect", return_value=None):
        expected = derivatives()
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_input(bad):
    runner, y = example("stress")
    y[-1, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        runner.loss(y.to("mps"))


def test_nd_directed_and_equal_graph():
    runner, y = example("nd", graph_mode="directed")
    check(runner, y)
    equal = ZADU([make_spec("nd", k=5)], y.numpy())
    check(equal, y)


def test_guards_and_noncontiguous(monkeypatch):
    runner, y = example("tnc")
    assert _training_mps.inspect(y.T.contiguous().to("mps").T) is None
    assert _training_mps.inspect(y.to("mps")[1:]) is None
    assert not _rank_mps.supported(2049, 10, 0.05)
    assert not _rank_mps.supported(2000, 33, 0.05)
    assert not _rank_mps.supported(2000, 5, 0.001)
    check(runner, y, temperature=0.001)
    monkeypatch.setattr(_training_mps, "_library", lambda: None)
    check(runner, y)


def test_pair_fallback_and_collapse():
    runner, y = example("pr")
    check(runner, y * 1e-20)
    check(runner, y * 1e20)
    with pytest.raises(ValueError, match="collapsed"):
        runner.loss(torch.ones_like(y, device="mps"))
    runner, y = example("stress")
    with pytest.warns(RuntimeWarning, match="coincide"):
        runner.loss(torch.zeros_like(y, device="mps"))


def test_last_lane_at_rank_capacity():
    runner, y = example("nh", n=2048, k=32)
    check(runner, y, label=np.arange(len(y)) % 5, temperature=1.0)


def test_native_rank_rejects_projection_kink(monkeypatch):
    from zadu import _rank_loss

    # A distant isolated neighbor has rank exactly k in float32. At
    # the hinge use the original float64 comparison and derivative.
    runner, y = example("tnc", k=1)
    x = runner.orig.copy()
    x[0] = 100
    x[1] = 100.01
    runner = ZADU([make_spec("tnc", k=1)], x)
    y[0] = 100
    y[1] = 100.01
    fallback = _rank_loss._first_order
    used = []

    def record(emb, *args):
        used.append(emb.device.type)
        return fallback(emb, *args)

    monkeypatch.setattr(_rank_loss, "_first_order", record)
    check(runner, y, objective="continuity", temperature=0.02)
    assert used == ["cpu", "mps"]


@pytest.mark.parametrize("metric", PAIR + RANK)
def test_combined_readback_checks_each_input(metric, monkeypatch):
    runner, y = example(metric)
    opts = dict(label=np.arange(len(y)) % 3) if metric in ("ca_tnc", "nh") else {}
    p = y.to("mps")
    reads = []
    total = _training_mps.Inspection.total

    def observe(self, *args):
        assert self._peak is None
        value = total(self, *args)
        reads.append(self._peak)
        return value

    monkeypatch.setattr(_training_mps.Inspection, "total", observe)
    result = runner.loss(p, **opts)
    assert result.ndim == 0 and result.device == p.device
    assert reads == [y.abs().max().item()]
    p[-1, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        runner.loss(p, **opts)
    assert reads[-1] < 0


@pytest.mark.parametrize("metric", ["nh", "lcmc", "nd"])
def test_constant_rank_loss_still_checks_finiteness(metric):
    runner, y = example(metric, k=256)
    y[0, 0] = float("inf")
    opts = dict(label=np.zeros(len(y))) if metric == "nh" else {}
    with pytest.raises(ValueError, match="finite"):
        runner.loss(y.to("mps"), **opts)


@pytest.mark.parametrize("n", [128, 256, 257, 513, 769, 1025, 1281, 1537, 1793])
def test_rank_group_boundaries(n):
    width = _rank_mps._width(n)
    assert width % 32 == 0 and n <= 8 * width < n + 256
    assert _rank_mps._library(width) is not None
    r, y = example("nh", n=n, k=7)
    check(r, y, label=np.arange(n) % 7)
