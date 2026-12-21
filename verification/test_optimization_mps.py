"""Cross-check queued MPS training against ordinary public loss and PyTorch Adam."""

import platform

import numpy as np
import pytest

from zadu import ZADU, make_spec

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS unavailable"
)
metal = pytest.mark.skipif(
    platform.machine() != "arm64"
    or not torch.backends.mps.is_available()
    or not hasattr(torch.mps, "compile_shader"),
    reason="Apple Metal compiler unavailable",
)


def example(alias="stress", n=137, **params):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 4))
    if alias == "kl_div":
        params.update(method="tsne", scale="none", perplexity=10)
    if alias in {"tnc", "ca_tnc", "nh", "nd", "lcmc", "mrre"}:
        params.setdefault("k", 5)
    y = rng.normal(size=(n, 2))
    opts = {"label": np.arange(n) % 4} if alias in {"ca_tnc", "nh"} else {}
    return ZADU([make_spec(alias, **params)], x), y, opts


def reference(runner, y, steps, opts):
    points = torch.tensor(y, device="mps", dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([points], lr=0.03, foreach=False)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = runner.loss(points, **opts)
        losses.append(loss.item())
        loss.backward()
        opt.step()
    losses.append(runner.loss(points, **opts).item())
    return points.detach().cpu().numpy(), losses


def test_cpu_is_default_and_device_validation(monkeypatch):
    r, y, _ = example()
    default = r.optimize(y, steps=2)
    assert default.dtype == np.float64
    np.testing.assert_array_equal(default, r.optimize(y, device="cpu", steps=2))
    for device in ("metal", "cuda", None, []):
        with pytest.raises(ValueError, match="device"):
            r.optimize(y, device=device)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS is unavailable"):
        r.optimize(y, device="mps")


def test_unsupported_mps_options():
    r, y, _ = example("ivm", measure="davies_bouldin")
    with pytest.raises(NotImplementedError, match="ivm"):
        r.optimize(y, device="mps")
    r, y, _ = example()
    with pytest.raises(ValueError, match="two embedding"):
        r.optimize(y[:, :1], device="mps")
    with pytest.raises(ValueError, match="label"):
        r.optimize(y, label=np.arange(len(y)), device="mps")


@mps
@pytest.mark.parametrize(
    "metric",
    [
        "stress",
        "sn_stress",
        "pr",
        "kl_div",
        "tnc",
        "ca_tnc",
        "mrre",
        "nh",
        "lcmc",
        "nd",
    ],
)
def test_windows_match_adam_and_history(metric):
    runner, y, opts = example(metric)
    initial = y.copy()
    steps = 19
    expected, losses = reference(runner, y, steps, opts)
    with torch.inference_mode():
        actual, h = runner.optimize(
            y, steps=steps, lr=0.03, device="mps", return_history=True, **opts
        )
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(initial, y)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(h["loss"], losses, rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        final = runner.optimize(y, steps=steps, lr=0.03, device="mps", **opts)
    np.testing.assert_array_equal(final, actual)
    _, cpu = runner.optimize(y, steps=1, lr=0.03, return_history=True, **opts)
    assert h.keys() == cpu.keys()
    for key in h:
        assert len(h[key]) == steps + 1
        assert h[key][0] == pytest.approx(cpu[key][0], rel=1e-3, abs=1e-6)
    if metric in {"tnc", "ca_tnc", "mrre"}:
        directions = (
            ("false", "missing")
            if metric == "mrre"
            else ("trustworthiness", "continuity")
        )
        for d in directions:
            loss = runner.loss(torch.from_numpy(actual).to("mps"), objective=d, **opts)
            key = next(key for key in h if key.endswith(d))
            assert h[key][-1] == pytest.approx(1.0 - loss.item(), abs=2e-6)


@metal
def test_invalid_mid_window_restores_both_moments(monkeypatch):
    from zadu import _optimization_mps as impl

    runner, y, opts = example()
    expected, losses = reference(runner, y, 21, opts)
    enqueue = impl._Objective.enqueue
    checked = impl._Objective.checked
    calls = []
    fallback = []

    def inject(self, points):
        record, grad = enqueue(self, points)
        calls.append(True)
        if len(calls) == 5:
            # All the later speculative coordinates are corrupt as well.
            return (grad.new_tensor(-float("inf")), record[1]), grad.fill_(float("nan"))
        return record, grad

    def trace(self, points):
        fallback.append(len(calls))
        return checked(self, points)

    monkeypatch.setattr(impl._Objective, "enqueue", inject)
    monkeypatch.setattr(impl._Objective, "checked", trace)
    result, h = runner.optimize(y, steps=21, lr=0.03, device="mps", return_history=True)
    assert fallback == [impl._WINDOW]
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(h["loss"], losses)


@mps
@pytest.mark.parametrize(
    "alias,direction",
    [
        ("tnc", "trustworthiness"),
        ("tnc", "continuity"),
        ("ca_tnc", "continuity"),
        ("mrre", "false"),
        ("mrre", "missing"),
    ],
)
def test_directional_history(alias, direction):
    r, y, opts = example(alias)
    opts.update(objective=direction, temperature=0.1)
    result, h = r.optimize(
        y, device="mps", steps=2, lr=0.03, return_history=True, **opts
    )
    expected, losses = reference(r, y, 2, opts)
    assert len(h) == 2
    key = next(k for k in h if k.endswith(direction))
    np.testing.assert_allclose(h[key], 1.0 - np.array(losses), atol=1e-6)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


@mps
@pytest.mark.parametrize("metric", ["tnc", "nd", "kl_div", "stress"])
def test_small_checked_path(metric):
    r, y, opts = example(metric, n=33)
    expected, losses = reference(r, y, 3, opts)
    result, h = r.optimize(
        y, device="mps", steps=3, lr=0.03, return_history=True, **opts
    )
    np.testing.assert_allclose(result, expected, atol=1e-6)
    np.testing.assert_allclose(h["loss"], losses, atol=1e-6)


@mps
def test_precision_and_constant_objectives():
    r, y, _ = example()
    with pytest.raises(ValueError, match="float32 range"):
        r.optimize(y * 1e50, steps=1, device="mps")
    with pytest.raises(ValueError, match="coincide in float32"):
        r.optimize(y + 1e10, steps=1, device="mps")
    with pytest.raises(ValueError, match="float32 Adam"):
        r.optimize(y, lr=1e40, steps=1, device="mps")
    for alias in ("nh", "lcmc", "nd"):
        runner, coords, kwargs = example(alias, k=len(y) - 1)
        coords.fill(0.0)
        points, h = runner.optimize(
            coords, steps=2, device="mps", return_history=True, **kwargs
        )
        np.testing.assert_array_equal(points, coords)
        assert h["loss"] == [h["loss"][0]] * 3


@mps
def test_repeated_seed_and_tensor_init():
    r, y, _ = example()
    options = dict(device="mps", steps=3, random_state=42)
    np.testing.assert_array_equal(
        r.optimize("random", **options), r.optimize("random", **options)
    )
    source = torch.tensor(y, dtype=torch.float32, device="mps", requires_grad=True)
    copy = source.detach().clone()
    np.testing.assert_array_equal(
        r.optimize(source, **options), r.optimize(y, **options)
    )
    assert torch.equal(source, copy) and source.grad is None
