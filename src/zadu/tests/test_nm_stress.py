"""Kruskal's primary and secondary treatment of ties (1964, section 8)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import OrderedPairStatistics, PairStrategy
from zadu.measures import non_metric_stress as nm


def column(*x):
    return np.array(x, dtype=float)[:, None]


def config(external):
    if not external:
        return ExecutionConfig()
    return ExecutionConfig(
        memory_budget=64, pair_order_strategy="external", temporary_budget="2MiB"
    )


def check(x, y, secondary, primary, tol=1e-14):
    defaults = make_spec("nm_stress")
    explicit = [make_spec("nm_stress", ties=t) for t in ("primary", "secondary")]
    assert nm.measure(x, y)["non_metric_stress"] == pytest.approx(secondary, abs=tol)
    assert nm.measure(x, y, ties="primary")["non_metric_stress"] == pytest.approx(
        primary, abs=tol
    )
    for external in (False, True):
        obj = ZADU(
            [defaults, *explicit], x, execution=config(external), return_local=True
        )
        scores, local = obj.measure(y)
        assert all(v is None for v in local)
        assert scores[0] == scores[2]
        for s, expected in zip(scores, (secondary, primary, secondary), strict=True):
            assert s == {"non_metric_stress": pytest.approx(expected, abs=tol)}
        r = obj.last_run_info["resources"][-1]
        assert r["consumer_indices"] == [0, 1, 2]
        assert set(r["details"]["ties"]) == {"primary", "secondary"}
        if external:
            assert r["details"]["workspace_removed"]
            assert (
                r["details"]["temporary_bytes_peak"]
                <= r["details"]["planned_temporary_bytes"]
            )


def test_exact_tie_and_one_ulp_apart():
    y = column(0, 1, 3)
    for k in (1, 4):
        check(column(0, 1, 2) * k, y, 1 / math.sqrt(28), 0)
        check(column(0, 1, np.nextafter(2.0, 3.0)) * k, y, 0, 0, 0)


@pytest.mark.parametrize("scale", [1.0, 1e-250, 1e250])
def test_scaling_and_residual(scale):
    x = column(0, 1, 2)
    check(x * scale, column(0, 1, 3) / scale, 1 / math.sqrt(28), 0)
    d = 2.0**-26
    check(
        x, column(0, 1, 2 + d) * scale, d / math.sqrt(12 + 12 * d + 4 * d**2), 0, 2e-16
    )


def test_tied_pairs_across_runs_and_shared_spearman():
    x = column(0, 0, 1, 2, 2)
    y = column(4, 1, 7, 5, 0)
    specs = [
        make_spec("srho"),
        make_spec("nm_stress", ties="primary"),
        make_spec("nm_stress"),
    ]
    for external in (False, True):
        obj = ZADU(specs, x, execution=config(external))
        for v in (y, y[::-1], y * 4):
            rho, p, s = obj.measure(v)
            assert rho == ZADU([specs[0]], x).measure(v)[0]
            assert p["non_metric_stress"] <= s["non_metric_stress"]
            assert p == pytest.approx(nm.measure(x, v, ties="primary"))
            assert s == pytest.approx(nm.measure(x, v))
            assert obj.last_run_info["resources"][-1]["consumer_indices"] == [0, 1, 2]
    for ties in ("primary", "secondary"):
        assert nm.measure(x, y, ties=ties) == pytest.approx(
            nm.measure(x[::-1], y[::-1], ties=ties)
        )


def test_equal_levels_two_rows_and_constant_input_distances():
    check(column(1, 2), column(4, 2), 0, 0, 0)
    # The mean of three identical 0.1 lengths should have no residual.
    u = column(0, 0, 0, 0.1)
    check(u, u, 0, 0, 0)
    check(np.eye(3), column(0, 1, 3), 1 / math.sqrt(7), 0)
    check(column(0, 1, 2), np.eye(3), 0, 0, 0)


def test_invalid_options_and_collapse():
    x = column(0, 1, 2)
    for bad in (None, "index", "Primary", []):
        with pytest.raises(ValueError, match="ties"):
            nm.measure(x, x, ties=bad)
        with pytest.raises(ValueError, match="ties"):
            ZADU([make_spec("nm_stress", ties=bad)], x)
    for ties in ("primary", "secondary"):
        for u, v in ((x, 0 * x), (0 * x, x)):
            with pytest.raises(ValueError, match="undefined"):
                nm.measure(u, v, ties=ties)
            for external in (True, False):
                with pytest.raises(ValueError, match="undefined"):
                    ZADU(
                        [make_spec("nm_stress", ties=ties)],
                        u,
                        execution=config(external),
                    ).measure(v)


def test_supplied_matrices_and_statistics():
    x, y = column(0, 1, 2), column(0, 1, 3)
    a, b = cdist(x, x), cdist(y, y)
    assert nm.measure(x, y, (a, b), ties="primary")["non_metric_stress"] == 0
    assert nm.measure(x, y, (a, b * 1e300))["non_metric_stress"] == pytest.approx(
        1 / math.sqrt(28)
    )
    for bad in (a[:-1], np.triu(a), a + 1, -a, a * np.nan, a * 0):
        with pytest.raises(ValueError):
            nm.measure(x, y, (bad, b))
    stats = OrderedPairStatistics(None, 0.5, PairStrategy.CONDENSED, 3)
    assert nm.measure(x, y, ordered_pair_statistics=stats)["non_metric_stress"] == 0.5
    with pytest.raises(RuntimeError, match="primary"):
        nm.measure(x, y, ordered_pair_statistics=stats, ties="primary")
    for bad in (
        replace(stats, pair_count=4),
        replace(stats, non_metric_stress=np.nan),
        replace(stats, non_metric_stress=-1),
    ):
        with pytest.raises(ValueError):
            nm.measure(x, y, ordered_pair_statistics=bad)
    with pytest.raises(ValueError):
        nm.measure(x, y, (a, b), stats)


def test_perfect_fit_with_adjacent_levels():
    # Several distinct levels differ by only one ulp in the computed lengths.
    x = (np.arange(100.0) * 1.0e151)[:, None]
    assert nm.measure(x, x)["non_metric_stress"] == 0.0
    for strategy in ("memory", "external"):
        obj = ZADU(
            [make_spec("nm_stress"), make_spec("nm_stress", ties="primary")],
            x,
            execution=ExecutionConfig(
                pair_order_strategy=strategy, temporary_budget="2MiB"
            ),
        )
        assert obj.measure(x) == [{"non_metric_stress": 0.0}] * 2


def test_short_but_distinct_lengths_do_not_become_ties():
    x = column(0, 1e-250, 3e-250, 1)
    y = column(0, 1, 3, 10)
    # The first three lengths are ordered, though all their squares underflow.
    # The last three computed original lengths are tied at one.
    # Projected lengths 7, 9 and 10 give SSE 14/3 and total energy 244.
    check(x, y, math.sqrt(7 / 366), 0)


@pytest.mark.parametrize("sizes", [[1, 2000, 1, 700], [1, 2, 1, 3] * 100, [1] * 80])
def test_primary_ties_sort_only_inside_each_run(sizes):
    from zadu.kernels import isotonic

    keys = np.repeat(np.arange(len(sizes)), sizes).astype(float)
    values = np.random.default_rng(789).random(len(keys))
    values[-1] = 0
    expected = values[np.lexsort((values, keys))]
    isotonic._sort_ties(keys, values)
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize("exponent", [-1074, -1024, -1023, 0, 1021, 1023])
def test_isotonic_binary_scaling_extremes(exponent):
    from zadu.kernels import isotonic

    keys = np.array([1.0, 1.0, 2.0, 4.0, 4.0])
    values = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    modes = ("primary", "secondary")
    actual = isotonic.scores(keys, np.ldexp(values, exponent), modes)
    assert actual == isotonic.scores(keys, values, modes)


def test_compiled_float32_residual_precision():
    from numba import config

    from zadu.kernels import isotonic

    if config.DISABLE_JIT:
        pytest.skip("Checks the compiled float32 arithmetic")
    keys = np.array([1, 1, 1, 2, 2, 3, 4, 4, 5, 6, 6], dtype=float)
    values = np.array(
        [2.1, 1.3, 1.7, 1.2, 0.2, 3, 4.7, 1.8, 1.5, 2.4, 1.5], dtype=np.float32
    )
    result, blocks = isotonic.scores(keys, values, ("secondary", "primary"))
    # Before accelerated scaling, the compiled energy used binary32 squares.
    assert result == pytest.approx(
        {"secondary": 0.41773985880718345, "primary": 0.41728672937658184},
        rel=0,
        abs=1e-15,
    )
    assert blocks == {"secondary": 2, "primary": 4}
