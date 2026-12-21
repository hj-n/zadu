"""Independent values, first derivatives, topology changes and checkpoint policy."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from zadu import ZADU, make_spec

from .checks import DATA, read
from .gi_loss_reference import quad

torch = pytest.importorskip("torch")
rng = np.random.default_rng(42)
X, Y = rng.normal(size=(11, 3)), rng.normal(size=(11, 2))
KITE = np.array([[0, 0], [1, 0], [2, 2], [0, 1]], float)
SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def runner(x=X, **params):
    return ZADU([make_spec("gi", **params)], x)


@pytest.mark.parametrize("case", read("fixtures/gi.json"), ids=lambda c: c["id"])
def test_fixed_fixtures(case):
    data = DATA[case["dataset"]]
    r = runner(data["original"], **case["params"])
    y = torch.tensor(data["projection"], dtype=torch.float64, requires_grad=True)
    actual = r.loss(y)
    assert actual.item() == r.measure(y.detach().numpy())[0]["gap_index"]
    assert actual.item() == pytest.approx(
        case["expected"]["gap_index"], abs=1e-12, rel=0
    )
    actual.backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("floor", [0.0, 0.4])
@pytest.mark.parametrize("h", [0.87, 1.0, 1.05])
def test_quad_oracle(floor, h):
    y = SQUARE.copy()
    y[2, 1] = h
    r = runner(KITE, denominator_floor=floor)
    for tau in [0.02, 0.05, 0.1]:
        loss = r.loss(torch.tensor(y), objective="soft", temperature=tau)
        assert loss.item() == pytest.approx(quad(KITE, y, tau, floor), abs=1e-13, rel=0)


def test_diagonal_switch_and_limit():
    r = runner(KITE)

    def pair(h, tau):
        y = torch.tensor(SQUARE)
        y[2, 1] = h
        return r.loss(y).item(), r.loss(y, objective="soft", temperature=tau).item()

    left, sl = pair(1 - 1e-7, 0.05)
    right, sr = pair(1 + 1e-7, 0.05)
    assert right - left > 0.39 and abs(sr - sl) < 1e-6
    assert pair(1.0, 0.05) == pytest.approx((0.0, 2 / 9))
    for h in (0.9, 1.1):
        hard, soft = pair(h, 1e-4)
        assert soft == pytest.approx(hard, abs=1e-14)


@pytest.mark.parametrize("mode", ["fixed", "soft"])
@pytest.mark.parametrize("floor", [0.0, 0.1])
def test_coordinate_gradients(mode, floor):
    r = runner(denominator_floor=floor)
    y = torch.tensor(Y, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: r.loss(z, objective=mode), (y,), atol=2e-7, rtol=1e-5
    )
    r.loss(y, objective=mode).backward()
    np.testing.assert_allclose(y.grad.sum(0), 0, atol=1e-12)
    assert abs((y.grad * y).sum().item()) < 1e-12


def test_quad_gradient_includes_moving_weights():
    r = runner(KITE)
    y = torch.tensor(SQUARE)
    y[2, 1] = 1.01
    loss = r.loss(y.requires_grad_(), objective="soft")
    loss.backward()
    step = 1e-6
    p = y.detach().numpy()
    for i, j in np.ndindex(p.shape):
        d = np.zeros_like(p)
        d[i, j] = step
        expected = (quad(KITE, p + d, 0.05) - quad(KITE, p - d, 0.05)) / (2 * step)
        assert y.grad[i, j].item() == pytest.approx(expected, abs=1e-8)
    assert y.grad[2, 1] > 0


@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_invariance(mode):
    p = rng.permutation(len(Y))
    y = torch.tensor(Y)
    f = runner().loss(y, objective=mode).item()
    for scale in [1e-180, 1.0, 1e180]:
        z = (Y[p, ::-1] + [12.0, 4.0]) * scale
        assert runner(X[p]).loss(
            torch.tensor(z), objective=mode
        ).item() == pytest.approx(f, abs=1e-12, rel=0)


@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_precomputed_and_metric(mode):
    y = torch.tensor(Y)
    for metric in ("euclidean", "cityblock"):
        # Integer cityblock distances preserve flat triangles exactly.
        x = X if metric == "euclidean" else np.rint(32 * X)
        d = squareform(pdist(x, metric))
        a = runner(d, metric="precomputed").loss(y, objective=mode)
        b = runner(x, metric=metric).loss(y, objective=mode)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_history_and_selected_iterate(mode):
    r = runner()
    original = Y.copy()
    y = torch.tensor(Y, requires_grad=True)
    adam = torch.optim.Adam([y], lr=0.09)
    trial = []
    for _ in range(10):
        trial.append(y.detach().numpy().copy())
        adam.zero_grad()
        r.loss(y, objective=mode).backward()
        adam.step()
    exact = [r.measure(t)[0]["gap_index"] for t in trial]
    with torch.inference_mode():
        z, h = r.optimize(Y, objective=mode, lr=0.09, steps=9, return_history=True)
    assert h["gap_index"] == exact
    np.testing.assert_array_equal(z, trial[np.argmin(exact)])
    np.testing.assert_array_equal(Y, original)
    np.testing.assert_array_equal(z, r.optimize(Y, objective=mode, lr=0.09, steps=9))
    assert (h["loss"] == exact) == (mode == "fixed")


@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_single_face_and_best_initial(mode):
    t = torch.tensor(SQUARE[:3], requires_grad=True)
    value = runner(KITE[:3]).loss(t, objective=mode)
    value.backward()
    assert value.item() == 0 and torch.count_nonzero(t.grad) == 0
    z, h = runner(KITE).optimize(SQUARE, objective=mode, steps=4, return_history=True)
    assert h["gap_index"][0] == 0
    np.testing.assert_array_equal(z, SQUARE)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_device(mode, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    y = torch.tensor(Y, dtype=torch.float32, device=device, requires_grad=True)
    z = y.detach().cpu().double().requires_grad_()
    r = runner()
    a = r.loss(y, objective=mode)
    b = r.loss(z, objective=mode)
    a.backward()
    b.backward()
    assert a.device == y.device and a.dtype == y.dtype
    torch.testing.assert_close(a.cpu(), b.float())
    torch.testing.assert_close(y.grad.cpu(), z.grad.float())


@pytest.mark.parametrize("method", ["loss", "optimize"])
def test_rejections(method):
    f = getattr(runner(), method)
    y = torch.tensor(Y)
    for options in [
        dict(objective="mean"),
        dict(temperature=0.1),
        dict(objective="fixed", temperature=0.1),
        dict(label=np.arange(len(y))),
    ]:
        with pytest.raises(ValueError):
            f(y, **options)
    for t in [0.0, -1.0, np.inf, np.nan, 1e-320]:
        with pytest.raises(ValueError, match="temperature"):
            f(y, objective="soft", temperature=t)
    for v in [
        y[:, :1],
        torch.cat((y, y), dim=1),
        y[:, 0:1].repeat(1, 2),
        torch.cat((y[:-1], y[:1])),
    ]:
        with pytest.raises(ValueError):
            f(v, objective="soft")
    with pytest.raises(ValueError, match="area"):
        getattr(runner(np.arange(len(y))[:, None]), method)(y)


@pytest.mark.parametrize("mode", ["fixed", "soft"])
def test_congruent_zero_gradient(mode):
    y = torch.tensor(Y, requires_grad=True)
    loss = runner(Y).loss(y, objective=mode)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(y.grad) == 0


def test_rounded_flat_cityblock_candidate():
    # The central point lies between the others in every coordinate.
    # Rounding its distances independently introduces a positive slack.
    from fractions import Fraction

    from zadu.measures.gap_index import _compute_areas

    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 2.0**-52], [0.5, 1.0]])
    face = np.array([[0, 1, 2], [0, 1, 3]])
    d = squareform(pdist(x, "cityblock"))
    assert _compute_areas(x, face, "cityblock")[0] == 0
    a, b, c = (Fraction(float(d[i, j])) for i, j in [(0, 1), (1, 2), (0, 2)])
    assert a + b > c
    assert _compute_areas(d, face, "precomputed")[0] > 0
