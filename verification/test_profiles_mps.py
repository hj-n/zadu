"""Device checks for O7 including hybrid objectives and ambiguous fits."""

import pickle
import platform

import numpy as np
import pytest

from zadu import ZADU, _profile_mps, make_spec

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS unavailable"
)
metal = pytest.mark.skipif(
    platform.machine() != "arm64" or not hasattr(torch.mps, "compile_shader"),
    reason="Metal compiler unavailable",
)

NATIVE = ["dtm", "ivm", "dsc", "cadi", "proc"]
HYBRID = ["nm_stress", "gi", "topo", "l_tnc", "srho"]


def case(alias, n=173, **options):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(n, 4))
    if alias == "cadi":
        options.setdefault("random_seed", 42)
    if alias == "dtm":
        options.setdefault("method", "topoae")
        options.setdefault("sigma", 0.1)
    if alias == "ivm":
        options.setdefault("measure", "silhouette")
    if alias == "l_tnc":
        options.setdefault("cvm", "dsc")
    if alias in ("proc", "topo"):
        options.setdefault("k", 10)
    r = ZADU([make_spec(alias, **options)], x)
    y = torch.tensor(
        rng.normal(size=(n, 2)), dtype=torch.float32, device="mps", requires_grad=True
    )
    label = np.arange(n) % 4 if alias in ("cadi", "dsc", "ivm", "l_tnc") else None
    return r, y, label


def compare(r, y, label):
    def run(points):
        loss = r.loss(points, label=label)
        (grad,) = torch.autograd.grad(loss * 2.7, points)
        assert loss.device == grad.device == points.device
        return loss.item(), grad.cpu()

    v, g = run(y)
    u, h = run(y.detach().cpu().requires_grad_())
    assert v == pytest.approx(u, rel=1e-3, abs=1e-6)
    assert (g - h).norm() <= 1e-6 + 1e-3 * h.norm()


@metal
@pytest.mark.parametrize("alias", [*NATIVE, "nm_stress"])
def test_metal_dispatch(alias, monkeypatch):
    from zadu import _pair_cpu

    r, y, label = case(alias)
    original = _pair_cpu.attach
    seen = []

    def record(points, *args):
        seen.append(points.device.type)
        return original(points, *args)

    monkeypatch.setattr(_pair_cpu, "attach", record)
    with torch.inference_mode():
        first = r.loss(y, label=label)
    compare(r, y, label)
    assert seen.count("mps") == 2
    assert torch.isfinite(first)
    assert not any(
        key.startswith("_metal") for key in vars(pickle.loads(pickle.dumps(r)))
    )


@pytest.mark.parametrize("alias", NATIVE + HYBRID)
def test_adam_against_public_mps_loss(alias):
    r, y, label = case(alias)
    kwargs = dict(label=label)
    if alias == "gi":
        # Hard GI always returns the earliest minimum, including step zero.
        kwargs["objective"] = "fixed"
    opt = torch.optim.Adam([y], lr=0.03, foreach=False)
    coords, losses = [], []
    initial = y.detach().clone()
    for i in range(18):
        opt.zero_grad(set_to_none=True)
        loss = r.loss(y, **kwargs)
        coords.append(y.detach().cpu().numpy().copy())
        losses.append(loss.item())
        if i != 17:
            loss.backward()
            opt.step()
    expected = coords[np.argmin(losses)] if alias == "gi" else coords[-1]
    with torch.inference_mode():
        result, h = r.optimize(
            initial, steps=17, lr=0.03, return_history=True, device="mps", **kwargs
        )
    assert result.dtype == np.float32
    np.testing.assert_allclose(h["loss"], losses, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
    _, ref = r.optimize(initial, steps=1, lr=0.03, return_history=True, **kwargs)
    assert ref.keys() == h.keys()
    for key in h:
        assert len(h[key]) == 18
        assert h[key][0] == pytest.approx(ref[key][0], rel=1e-3, abs=1e-6)


@metal
@pytest.mark.parametrize("alias", ["dtm", "dsc", "ivm", "cadi", "nm_stress"])
def test_hessian_rebuild(alias, monkeypatch):
    from zadu import _training_mps

    r, y, label = case(alias)
    v = torch.randn_like(y)

    def hvp():
        (g,) = torch.autograd.grad(r.loss(y, label=label), y, create_graph=True)
        return torch.autograd.grad((v * g).sum(), y)[0]

    observed = hvp()
    monkeypatch.setattr(_training_mps, "inspect", lambda points: None)
    expected = hvp()
    torch.testing.assert_close(observed, expected, rtol=2e-3, atol=2e-5)


@metal
@pytest.mark.parametrize("alias", ["ivm", "dsc", "dtm", "proc"])
def test_sensitive_steps_use_reference(alias):
    r, y, label = case(alias)
    with torch.no_grad():
        if alias == "dtm":
            y.mul_(0.001)
            y[:4] = y.new_tensor([[0.0, 2.0], [0.0, -2.0], [2.0, 0.0], [-2.0, 0.0]])
        elif alias == "proc":
            y[:, 1] = 0.0
        else:
            label = np.arange(len(y)) % 3
            y[:, 0] = y.new_tensor([0.0, -1.0, 1.0])[torch.tensor(label, device="mps")]
            y[:, 1] = 0.0
    profile = _profile_mps.prepare(r, y, label, None)
    val, _ = profile.enqueue(y)
    assert not (0 <= val.item() < float("inf"))
    compare(r, y, label)


@metal
@pytest.mark.parametrize("alias", ["ivm", "dsc"])
def test_singleton_and_label_change(alias):
    r, y, label = case(alias)
    label[0] = 90
    compare(r, y, label)
    label[1::3] = 5
    compare(r, y, label)


@pytest.mark.parametrize("mode", ["legacy", "uniform_triplets"])
def test_cadi_mutable_draw_is_fixed_in_optimize(mode):
    a, y, labels = case("cadi", random_seed=np.random.default_rng(5), sampling=mode)
    b, _, _ = case("cadi", random_seed=np.random.default_rng(5), sampling=mode)
    _, h = a.optimize(
        y, label=labels, steps=4, lr=0.01, device="mps", return_history=True
    )
    assert h["loss"][0] == pytest.approx(b.loss(y, label=labels).item(), abs=1e-6)
    assert a.loss(y, label=labels).item() == pytest.approx(
        b.loss(y, label=labels).item(), abs=1e-6
    )


@pytest.mark.parametrize("retry", [False, True])
def test_invalid_ray_and_congruence(monkeypatch, retry):
    r, y, label = case("cadi")
    with pytest.raises(ValueError, match="zero-length"):
        r.loss(torch.zeros_like(y), label=label)
    x = y.detach().cpu().numpy()
    r = ZADU([make_spec("proc", k=10)], x)
    if retry:
        from zadu import _optimization_mps

        monkeypatch.setattr(_optimization_mps._Objective, "valid", lambda *args: False)
    result, h = r.optimize(y, device="mps", steps=4, return_history=True)
    np.testing.assert_array_equal(result, x)
    assert h["loss"] == [h["loss"][0]] * 5


@pytest.mark.parametrize("alias", ["ivm", "dsc"])
def test_checked_class_sums_match_host(alias):
    r, y, label = case(alias, n=513)
    reference = _profile_mps.prepare(r, y, label, None).reference
    host = y.detach().cpu().requires_grad_()
    expected = r.loss(host, label=label)
    (grad,) = torch.autograd.grad(expected, host)
    for _ in range(2):
        actual = reference(y)
        (observed,) = torch.autograd.grad(actual, y)
        assert actual.item() == expected.item()
        torch.testing.assert_close(observed.cpu(), grad, atol=0, rtol=0)


@metal
@pytest.mark.parametrize("alias", NATIVE)
def test_combined_profile_validation(alias, monkeypatch):
    from zadu import _training_mps

    def reject(*args):
        pytest.fail("unexpected separate input reduction")

    r, y, label = case(alias)
    monkeypatch.setattr(_training_mps, "bounds", reject)
    compare(r, y, label)
    bad = y.detach().clone()
    bad[-1, 1] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        r.loss(bad, label=label)


def test_nonfinite_cadi_does_not_consume_draw():
    r, y, label = case("cadi", random_seed=np.random.default_rng(2026))
    # Resolution copies the spec. Check the generator the sampler actually uses.
    seed = r._metrics[0].params["random_seed"]
    before = seed.bit_generator.state
    bad = y.detach().clone()
    bad[-1, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        r.loss(bad, label=label)
    assert seed.bit_generator.state == before
    r.loss(y, label=label)
    assert seed.bit_generator.state != before
