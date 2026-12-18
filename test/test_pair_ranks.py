"""Global pair ranks use the actual distance even when the sort key collides."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr

from zadu import ZADU, make_spec
from zadu.kernels import pair_ranks


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "kind", ["grid", "sparse", "constant", "signed_zero", "continuous", "collision"]
)
def test_sorted_midranks_match_scipy(dtype, kind):
    rng = np.random.default_rng(42)
    a = rng.normal(size=70000).astype(dtype)
    a = np.abs(a)
    if kind == "grid":
        a = np.sqrt(rng.integers(0, 65535, len(a)).astype(dtype))
    elif kind == "sparse":
        a[0] = a[-1]
    elif kind == "constant":
        a.fill(2)
    elif kind == "signed_zero":
        a[:4] = [-0.0, 0.0, 0.0, -0.0]
    elif kind == "collision":
        a.fill(1)
        a[-2] = np.nextafter(dtype(1), dtype(2))
    original = a.copy()
    a.flags.writeable = False
    ids, values, method = pair_ranks.order(a)
    if kind == "grid":
        assert method == "verified_uint16"
    if kind == "collision":
        assert method != "verified_uint16"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(values, a[ids])
    np.testing.assert_array_equal(pair_ranks.midranks(values), rankdata(a)[ids])
    np.testing.assert_array_equal(pair_ranks.ranks(a), rankdata(a))
    np.testing.assert_array_equal(a, original)


def test_one_order_per_space_and_reuse_across_embeddings(monkeypatch):
    x = np.arange(400.0).reshape(400, 1) % 31
    y = np.random.default_rng(42).normal(size=(400, 2))
    specs = [
        make_spec("srho"),
        make_spec("nm_stress"),
        make_spec("nm_stress", ties="primary"),
    ]
    calls = []
    order = pair_ranks.order

    def track(distances):
        calls.append(len(distances))
        return order(distances)

    monkeypatch.setattr(pair_ranks, "order", track)
    runner = ZADU(specs, x)
    a = runner.measure(y)
    assert len(calls) == 2
    assert runner.measure(y) == a
    assert len(calls) == 3
    # Sorting within a tie for primary stress must not change which
    # embedded length corresponds to each pair in the Spearman calculation.
    assert a[0]["spearman_rho"] == pytest.approx(
        spearmanr(pdist(x), pdist(y)).statistic, abs=1e-14, rel=0
    )
    for spec, result in zip(specs[1:], a[1:], strict=True):
        assert result == pytest.approx(ZADU([spec], x).measure(y)[0], abs=1e-14, rel=0)
    records = {r["kind"]: r["details"] for r in runner.last_run_info["resources"]}
    assert records["pair_order"]["ordering"] == "verified_uint16"
    assert records["ordered_pair_statistics"]["ordering_reused"]


def test_unsigned_order_respects_subnormals_and_full_float_range():
    a = np.linspace(0.0, 1.0, 65536)
    a[:5] = [
        np.finfo(float).max,
        0.0,
        np.nextafter(0.0, 1.0),
        1.0,
        np.nextafter(1.0, 2.0),
    ]
    a = a[::-1]
    ids, values, method = pair_ranks.order(a)
    assert method == "unsigned_bits"
    np.testing.assert_array_equal(values, np.sort(a))
    np.testing.assert_array_equal(pair_ranks.midranks(values), rankdata(a)[ids])
