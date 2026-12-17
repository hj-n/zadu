"""Public T&C behavior, including the shared-priority boundary cases."""

from fractions import Fraction

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.backends.numpy_backend import NumpyResourceProvider
from zadu.kernels.tnc import EXPECTED_CELL_BYTES, _joint
from zadu.measures import trustworthiness_continuity as tnc
from zadu.measures.utils.knn import knn_with_ranking


def _column(values):
    return np.array(values, dtype=float)[:, None]


def test_default_and_index_at_a_cutoff_tie():
    x, y = _column([0, 1, 3, 7, 15]), _column([0, 1, -1, 4, 10])
    default, local = tnc.measure(x, y, k=1, return_local=True)
    assert default == pytest.approx(dict(trustworthiness=5 / 6, continuity=23 / 30))
    index = tnc.measure(x, y, k=1, tie_method="index")
    assert index == pytest.approx(dict(trustworthiness=13 / 15, continuity=4 / 5))
    order = [3, 2, 1, 4, 0]
    permuted, pointwise = tnc.measure(x[order], y[order], k=1, return_local=True)
    assert permuted == pytest.approx(default)
    for key in local:
        np.testing.assert_array_equal(pointwise[key], local[key][order])
    assert index != tnc.measure(x[order], y[order], k=1, tie_method="index")


@pytest.mark.parametrize("method", ["expected", "index"])
def test_full_domain(method):
    x, y = _column([0, 1, 3, 7]), _column([0, 3, 7, 1])
    specs = [make_spec("tnc", k=k, tie_method=method) for k in (1, 2)]
    scores = ZADU(specs, x).measure(y)
    assert scores == [
        dict(trustworthiness=0.25, continuity=0.5),
        dict(trustworthiness=0.0, continuity=0.0),
    ]
    for k in (1, 2):
        assert tnc.measure(x, y, k=k, tie_method=method) == scores[k - 1]
    z = np.zeros((22, 1))
    assert tnc.measure(z, z, tie_method=method) == dict(
        trustworthiness=1.0, continuity=1.0
    )
    with pytest.raises(ValueError, match="n - 2"):
        ZADU([make_spec("tnc", tie_method=method)], z[:-1])
    with pytest.raises(ValueError, match="n / 2"):
        ZADU([make_spec("ca_tnc", k=2)], x)


def test_overlapping_boundary_groups():
    # At anchor 0 the tied sets are {1,2,3,4} and {3,4,5,6}.
    # Exact scores from the shared-order definition over the six candidates.
    x, y = _column([0, 1, 1, 1, 1, 2, 2]), _column([0, 2, 2, 1, 1, 1, 1])
    _, local = tnc.measure(x, y, k=2, return_local=True)
    assert local["local_trustworthiness"][0] == pytest.approx(18 / 35)
    assert local["local_continuity"][0] == pytest.approx(18 / 35)


@pytest.mark.parametrize(
    "peers,expected",
    [
        ((1, 1, 1, 0, 0), Fraction(1, 12)),
        ((3, 2, 2, -1, 1), Fraction(9, 56)),
        ((4, 0, 1, -2, 0), Fraction(2, 15)),
        ((5, 7, 4, -3, 6), Fraction(668183, 1750320)),
        ((12, 10, 8, -8, 7), Fraction(35568074348, 410237366175)),
        ((2, 2, 2, -4, 0), Fraction(0)),
    ],
)
def test_joint_against_exact_priority_draws(peers, expected):
    assert _joint(*peers) == expected


@pytest.mark.parametrize(
    "method,error",
    [
        ("stable", ValueError),
        ("average", ValueError),
        (None, TypeError),
        (True, TypeError),
    ],
)
def test_bad_tie_rule_at_both_entry_points(method, error):
    x = np.arange(6.0)[:, None]
    with pytest.raises(error, match="tie_method"):
        tnc.measure(x, x, k=1, tie_method=method)
    with pytest.raises(error, match="tie_method"):
        ZADU([make_spec("tnc", k=1, tie_method=method)], x)


def test_rank_only_cache_needs_explicit_index():
    x = _column([0, 1, -1, 4, 7])
    ids, ranks = knn_with_ranking(x, 3)
    cache = (ids, ranks.astype(np.uint32)) * 2
    with pytest.raises(ValueError, match="tie_method"):
        tnc.measure(x, x, k=2, knn_ranking_info=cache)
    assert tnc.measure(x, x, k=2, knn_ranking_info=cache, tie_method="index") == dict(
        trustworthiness=1.0, continuity=1.0
    )


def test_mixed_runner_reuses_only_compatible_resources():
    x, y = _column([0, 1, 3, 7, 15]), _column([0, 1, -1, 4, 10])
    specs = [
        make_spec("tnc", k=1),
        make_spec("tnc", k=1, tie_method="index"),
        make_spec("tnc", k=3),
        make_spec("tnc", k=1, tie_method="expected"),
    ]
    runner = ZADU(specs, x, return_local=True)
    for projection in (y, x):
        scores, local = runner.measure(projection)
        for i, spec in enumerate(specs):
            want, rows = tnc.measure(x, projection, return_local=True, **spec["params"])
            assert scores[i] == want
            for key in rows:
                np.testing.assert_array_equal(rows[key], local[i][key])
        info = runner.last_run_info
        assert info["metrics"][0]["effective_params"] == dict(
            k=1, tie_method="expected"
        )
        (resource,) = [r for r in info["resources"] if r["kind"] == "expected_tnc"]
        assert resource["consumer_indices"] == [0, 2, 3]
        assert resource["details"]["requested_ks"] == [1, 3]
        assert resource["bytes"] == 2 * 2 * len(x) * 8
        assert resource["released"]
        assert (
            sum(r["bytes"] for r in info["resources"]) == runner.estimated_cache_bytes
        )
        assert runner._execution_plan.rank_comparison_plan.k == 1


def test_geodesic_and_one_row_work_budget():
    x = np.array([[3.0, 0.0], [-3.0, 0.0], [-3.0, 0.0], [-2.5, 0.0], [-2.3, 0.0]])
    unwrapped = x.copy()
    unwrapped[0, 0] -= 2 * np.pi
    y = _column([0, 1, -1, 4, 10])
    specs = [make_spec("tnc", k=1)]
    budget = len(x) * (16 + EXPECTED_CELL_BYTES)
    # A monotone position along a great circle has the same order as
    # these scalar angles, including one pair of coincident observations.
    runner = ZADU(
        specs, x, geodesic=True, execution=ExecutionConfig(memory_budget=budget)
    )
    target = tnc.measure(unwrapped, y, k=1)
    assert target != tnc.measure(x, y, k=1)
    assert runner.measure(y)[0] == pytest.approx(target)
    assert runner.last_run_info["resources"][0]["details"]["block_rows"] == 1
    with pytest.raises(MemoryError):
        ZADU(specs, x, execution=ExecutionConfig(memory_budget=budget - 1))


def test_inherited_cpu_fallback_is_visible():
    class OtherProvider(NumpyResourceProvider):
        name = "other"

    x = _column([0, 1, 1, 2])
    built = OtherProvider().build_expected_tnc(
        x, x, (1,), work_bytes=4096, geodesic=False
    )
    assert built.implementation == "numpy"
    assert built.details["requested_provider"] == "other"
    assert built.details["provider_fallback"]
    np.testing.assert_array_equal(built.value, 0)
