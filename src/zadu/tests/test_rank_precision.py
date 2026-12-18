"""Small independent rational oracles for the Euclidean ordering contract."""

from fractions import Fraction

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.kernels.ranking import RankStats, rank_rows
from zadu.measures import neighborhood_hit, steadiness_cohesiveness
from zadu.measures.utils.knn import knn, knn_with_ranking


def _reference(points, i):
    data = [[Fraction(v) for v in values] for values in points.tolist()]
    return sorted(
        (sum((a - b) ** 2 for a, b in zip(data[i], row, strict=True)), j)
        for j, row in enumerate(data)
        if j != i
    )


@pytest.mark.parametrize(
    "points",
    [
        np.array([[5.4, 3.9, 1.7, 0.4], [5.1, 3.8, 1.5, 0.3], [5.1, 3.8, 1.6, 0.2]]),
        np.array([0, 2e-200, 1e-200, -1e-200, 0])[:, None],
        np.array([0, 1e300, 2e300, -1e300, np.nextafter(0.0, 1.0)])[:, None],
        np.array([2**63, 2**63 + 3, 2**63 + 2, 2**63 + 4], dtype=np.uint64)[:, None],
        np.array([0.25, 1.25, 1.25, 1.25, -0.75, 0.25, 0.25], dtype=np.float32)[
            :, None
        ],
        np.array([[0, 0], [1, 2**-50], [1, 0], [1, -(2**-50)]], dtype=float),
        np.array([0.0, *([0.3, -0.3] * 8)])[:, None],
        np.array(
            [2**62, -(2**62), 0, -1, 1, 7, -4, 9, 10, 13, -13], dtype=np.int64
        )[:, None],
    ],
    ids=[
        "iris",
        "underflow",
        "mixed_range",
        "large_uint",
        "duplicates",
        "near_order",
        "large_tie",
        "wide_int",
    ],
)
def test_neighbors_ranks_and_tie_intervals_match_fraction_oracle(points):
    k = 2
    indices, ranking = knn_with_ranking(points, k)
    np.testing.assert_array_equal(indices, knn(points, k))
    for i, group in enumerate(rank_rows(points, k, block_rows=1)):
        expected = _reference(points, i)
        assert indices[i].tolist() == [j for _, j in expected[:k]]
        assert ranking[i, i] == 0
        assert [int(ranking[i, j]) for _, j in expected] == list(range(1, len(points)))
        distances = [d for d, _ in expected]
        boundary = distances[k - 1]
        assert group.indices.tolist() == [j for d, j in expected if d <= boundary]
        lo, hi = group.intervals()
        for pos, (low, high) in enumerate(zip(lo, hi, strict=True)):
            assert low == 1 + sum(d < distances[pos] for d in distances)
            assert high == sum(d <= distances[pos] for d in distances)


def test_refinement_is_visible_and_invariant_to_blocks_and_other_metrics():
    # Iris 5, 19, 46. Rounded Euclidean distances can put row 19 first.
    x = np.array(
        [[5.4, 3.9, 1.7, 0.4], [5.1, 3.8, 1.5, 0.3], [5.1, 3.8, 1.6, 0.2], [1, 2, 3, 4]]
    )
    y = np.array([0.0, 5.0, 1.0, 3.0])[:, None]
    labels = np.array([0, 1, 0, 1])
    specs = [
        make_spec("tnc", k=1, tie_method="index"),
        make_spec("nh", k=1),
        make_spec("lcmc", k=1),
    ]
    runner = ZADU(specs, x)
    actual = runner.measure(y, labels)
    assert runner.orig_knn_indices[0, 0] == 2
    assert runner.last_run_info["resources"][0]["details"]["refined_rows"] > 0
    assert runner.last_run_info["resources"][0]["details"]["order"] == "index"
    small = ZADU(
        specs,
        x,
        execution=ExecutionConfig(
            memory_budget=runner.estimated_cache_bytes + len(x) * 64
        ),
    )
    assert small.measure(y, labels) == actual
    info = small.last_run_info["resources"]
    assert info[0]["details"]["block_count"] == len(x)
    assert ZADU(specs[:1], x).measure(y)[0] == actual[0]


def test_index_ties_preserve_entire_boundary_without_sorting_other_groups():
    points = np.array([0, 1, -1, 2, -2])[:, None]
    stats = RankStats()
    rows = list(rank_rows(points, 1, 2, stats))
    assert rows[0].indices.tolist() == [1, 2]
    assert stats.boundary_tie_rows > 0
    assert stats.refined_rows == 0


def test_injected_nh_checks_order_and_consumes_only_requested_width():
    y = np.arange(5)[:, None]
    labels = np.zeros(len(y))
    table = knn(y, 2)
    assert neighborhood_hit.measure(y, labels, k=1, knn_info=table) == {
        "neighborhood_hit": 1.0
    }
    for bad in (
        table[:, :0],
        table[::-1],
        table[:, ::-1],
        table[:3],
        table.astype(float),
    ):
        with pytest.raises((TypeError, ValueError)):
            neighborhood_hit.measure(y, labels, k=1, knn_info=bad)
    for invalid in [0, -1, 5, table[0, 1]]:
        bad = table.copy()
        bad[0, 0] = invalid
        with pytest.raises(ValueError):
            neighborhood_hit.measure(y, labels, k=1, knn_info=bad)


def test_snc_uses_same_order_for_equal_distance_walks():
    x = np.array([0.0, 1.0, -1.0, 3.0, -3.0])[:, None]
    y = np.array([0.0, 2.0, 3.0, 4.0, 5.0])[:, None]
    params = dict(
        k=3,
        iteration=20,
        walk_num_ratio=0.8,
        clustering_strategy="2-means",
        random_state=42,
    )
    direct = steadiness_cohesiveness.measure(x, y, **params)
    runner = ZADU([make_spec("snc", **params)], x)
    assert runner.orig_knn_indices[0].tolist() == [1, 2, 3]
    assert runner.measure(y)[0] == direct


def test_grid_fast_path_and_unrepresentable_integer_distances():
    from zadu.measures.utils.knn import knn_from_distance_matrix

    grid = np.array([0.0, 2.0, -2.0, 1.0])[:, None]
    stats = RankStats()
    rows = list(rank_rows(grid, 1, 1, stats))
    assert stats.integer_grid and rows[0].indices.tolist() == [3]
    # Keep integer distance order even when conversion to float64 would tie.
    d = np.array(
        [[0, 2**60 + 1, 2**60], [2**60 + 1, 0, 1], [2**60, 1, 0]], dtype=np.int64
    )
    assert knn_from_distance_matrix(d, 1)[0, 0] == 2
    d[0, 1] += 1
    with pytest.raises(ValueError, match="symmetric"):
        knn_from_distance_matrix(d, 1)
    with pytest.raises(ValueError, match="match points"):
        knn_with_ranking(grid, 1, np.eye(2))


def test_cached_rank_matrix_is_checked_before_scoring():
    from zadu.measures import trustworthiness_continuity

    x = np.arange(6)[:, None]
    ids, ranks = knn_with_ranking(x, 3)
    direct = trustworthiness_continuity.measure(x, x, k=1, tie_method="index")
    assert direct == trustworthiness_continuity.measure(
        x, x, k=1, tie_method="index", knn_ranking_info=(ids, ranks, ids, ranks)
    )
    with pytest.raises(ValueError, match="disagree"):
        trustworthiness_continuity.measure(
            x,
            x,
            k=1,
            tie_method="index",
            knn_ranking_info=(ids[:, ::-1], ranks, ids, ranks),
        )
    with pytest.raises(ValueError, match="permutation"):
        trustworthiness_continuity.measure(
            x,
            x,
            k=1,
            tie_method="index",
            knn_ranking_info=(ids, ranks, ids, np.zeros_like(ranks)),
        )
