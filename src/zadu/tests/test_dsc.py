"""Distance Consistency, Sips et al. (2009), Definition 4, with both tie policies."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.kernels import dsc
from zadu.measures import distance_consistency as metric
from zadu.measures.utils.vectorized import iter_row_blocks


def both(y, labels, strict, first):
    x = np.zeros((len(y), 1))
    specs = [
        make_spec("dsc"),
        make_spec("dsc", tie_method="first_label"),
        make_spec("dsc", tie_method="strict"),
    ]
    runner = ZADU(specs, x)
    expected = [{"distance_consistency": v} for v in (strict, first, strict)]
    assert runner.measure(y, label=labels) == expected
    assert [metric.measure(y, labels, **s.get("params", {})) for s in specs] == expected
    assert [
        r["effective_params"]["tie_method"] for r in runner.last_run_info["metrics"]
    ] == ["strict", "first_label", "strict"]
    assert runner.last_run_info["resources"] == []


def test_relabeling_only_affects_first_label():
    y = np.array([0.0, 4.0, 5.0, 7.0])[:, None]
    both(y, ["a", "a", "b", "b"], 3 / 4, 1)
    both(y, ["b", "b", "a", "a"], 3 / 4, 3 / 4)
    both(y, [42, 42, -7, -7], 3 / 4, 3 / 4)


def test_coincident_centroids_and_singletons():
    both(np.array([-3, 0, 3, -1, 1])[:, None], [0, 0, 0, 1, 1], 0, 3 / 5)
    both(np.array([-3, 0, 3, -1, 1])[:, None], [1, 1, 1, 0, 0], 0, 2 / 5)
    # A tie between two rivals farther away than the own center is harmless.
    both(np.array([0, -1, 1])[:, None], [1, 2, 3], 1, 1)
    both(np.zeros((3, 2)), [2, 1, 0], 0, 1 / 3)


def test_euclidean_distance_changes_which_center_wins():
    # From the origin, (3,3) is farther than (4,0) in L2, closer in L-infinity.
    both(np.array([[0, 0], [6, 6], [4, 0]]), [0, 0, 1], 2 / 3, 2 / 3)
    # From the origin, (2,2) is closer than (3,0) in L2, farther in L1.
    both(np.array([[0, 0], [4, 4], [3, 0]]), [0, 0, 1], 1, 1)


def test_separated_rows_skip_exact_arithmetic(monkeypatch):
    def unexpected(*args):
        pytest.fail("Well-separated centroid distances should resolve in float64")

    monkeypatch.setattr(dsc, "_exact_hit", unexpected)
    both(np.array([[0], [2], [8], [10]]), [0, 0, 1, 1], 1, 1)


def test_multiclass_scores_do_not_average_pair_scores():
    labels = [0, 0, 1, 1, 2, 2]
    x = np.array([[2, 3], [-2, -3], [-2, 0], [6, 0], [0, -2], [0, 6]])
    y = np.array([[2, -2], [-2, 2], [5, 6], [-1, -6], [6, 5], [-6, -1]])
    both(x, labels, 0.5, 0.5)
    both(y, labels, 0, 0)
    runner = ZADU([make_spec("dsc")], x)
    assert runner.measure_many([x, y], labels) == [
        [{"distance_consistency": 0.5}],
        [{"distance_consistency": 0}],
    ]


@pytest.mark.parametrize(
    "scale,dtype",
    [(1e-200, float), (1e200, float), (1e20, np.float32), (1e-30, np.float32)],
)
def test_extreme_scales(scale, dtype):
    y = np.array([0, 2, 8, 10], dtype=dtype)[:, None] * scale
    with np.errstate(all="raise"):
        both(y, [0, 0, 1, 1], 1, 1)


def test_scaling_cannot_erase_the_only_separating_axis():
    y = np.array([[0, 0], [0, 2e-200], [0, 8e-200], [0, 1e-199], [1e200, 0]])
    both(y, [0, 0, 1, 1, 2], 1, 1)


def test_large_offset_and_cancellation_are_order_independent():
    both((np.arange(4, dtype=float) + 2**52)[:, None], [1, 1, 0, 0], 1, 1)
    m = float(2**55)
    for group in [[m, 2, -m], [m, -m, 2]]:
        both(np.array([*group, 0, 0])[:, None], [0, 0, 0, 1, 1], 4 / 5, 4 / 5)


def test_blocked_exact_comparison_preserves_row_ids(monkeypatch):
    def blocks(n, width):
        return iter_row_blocks(n, width, max_block_bytes=width * 2)

    monkeypatch.setattr(dsc, "iter_row_blocks", blocks)
    # The query at 4 ties, but the next representable number breaks the tie.
    for value, strict, first in [
        (4.0, 3 / 4, 1),
        (np.nextafter(4.0, 0.0), 1, 1),
        (np.nextafter(4.0, 5.0), 3 / 4, 3 / 4),
    ]:
        both(np.array([5, 7, 0, value])[:, None], [1, 1, 0, 0], strict, first)


@pytest.mark.parametrize(
    "method,error",
    [
        ("index", ValueError),
        ("first", ValueError),
        (None, TypeError),
        (False, TypeError),
    ],
)
def test_invalid_tie_method(method, error):
    y = np.arange(4)[:, None]
    with pytest.raises(error, match="tie_method"):
        metric.measure(y, [0, 0, 1, 1], tie_method=method)
    with pytest.raises(error, match="tie_method"):
        ZADU([make_spec("dsc", tie_method=method)], y)


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 2], [1, 2, np.nan]])
def test_invalid_labels(labels):
    y = np.arange(3)[:, None]
    with pytest.raises(ValueError):
        metric.measure(y, labels)
    with pytest.raises(ValueError):
        ZADU([make_spec("dsc")], y).measure(y, label=labels)


def test_reject_complex_coordinates():
    with pytest.raises(TypeError, match="real"):
        metric.measure(np.array([[0j], [1j]]), [0, 1])
