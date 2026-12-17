"""SnC normalizers, fixed comparisons, sampling and coverage."""

import math
from fractions import Fraction as F

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from zadu import ZADU, make_spec
from zadu.kernels.snc import Registrations, observed_scales, relative_loss, weighted_snn
from zadu.measures import steadiness_cohesiveness as snc
from zadu.measures.utils.snc_cpu import SNCCPU

X = np.array([124.0, 30, 9, 146, 128])[:, None]
Y = np.array([29.0, 30, 166, 41, 7])[:, None]
PARAMS = dict(iteration=1, clustering_strategy="2-means", random_state=3, k=3)


def both(x, y, **params):
    (scores, local), info = snc.measure(
        x, y, return_local=True, return_info=True, **params
    )
    obj = ZADU([make_spec("snc", **params)], x, return_local=True)
    (scheduled,), (points,) = obj.measure(y)
    assert obj.last_run_info["metrics"][0]["directions"] == info
    for d, v in scores.items():
        np.testing.assert_equal(scheduled[d], v)
        np.testing.assert_array_equal(points["local_" + d], local["local_" + d])
    return scores, local, info


@pytest.mark.parametrize(
    "mode,expected", [("theoretical", 454 / 485), ("paper", -219 / 7469)]
)
def test_fixed_lean_witness_both_directions(monkeypatch, mode, expected):
    monkeypatch.setattr(
        SNCCPU, "_prepare_iteration", lambda self, mode: (np.arange(3), None)
    )
    monkeypatch.setattr(SNCCPU, "_clustering", lambda *args: np.array([0, 1, 1]))
    for x, y, d, other in [
        (X, Y, "steadiness", "cohesiveness"),
        (Y, X, "cohesiveness", "steadiness"),
    ]:
        values, local, info = both(x, y, mode=mode, **PARAMS)
        assert values[d] == pytest.approx(expected, abs=1e-15, rel=0)
        assert values[other] == 1.0
        assert info[d]["total_weight"] == info[d]["positive_weight"] == 2
        assert info[other]["positive_weight"] == 0
        assert info[d]["observations"] == [2, 1, 1, 0, 0]
        np.testing.assert_array_equal(
            local["local_" + d], [0, 0.5, 0.5, np.nan, np.nan]
        )
        np.testing.assert_array_equal(
            local["local_" + other], [1, 1, 1, np.nan, np.nan]
        )


def test_default_and_paper_on_sampled_witness():
    assert both(X, Y, **PARAMS)[0]["steadiness"] == 454 / 485
    value = both(X, Y, mode="paper", **PARAMS)[0]
    assert value["steadiness"] == pytest.approx(-219 / 7469)
    assert value["cohesiveness"] == 1


def test_alpha_extremes():
    tiny = np.nextafter(0.0, 1.0)
    scores = both(X, Y, mode="paper", alpha=tiny, **PARAMS)[0]
    # At this precision the positive-alpha limit rounds to the same float.
    loss = 1 / F(9, 20) - 1 / F(17, 24)
    peak = 1 / F(3, 10) - 1 / F(5, 12)
    assert scores["steadiness"] == pytest.approx(
        float(1 - loss / peak), abs=1e-15, rel=0
    )
    x = np.array([0.0, 9, 3, 7])[:, None]
    y = np.array([0.0, 9, 4, 7])[:, None]
    v = both(
        x,
        y,
        k=2,
        random_state=1,
        iteration=1,
        clustering_strategy="2-means",
        mode="legacy",
        alpha=1e16,
    )[0]
    assert v["steadiness"] == pytest.approx(0.5)


@pytest.mark.parametrize("mode", ["theoretical", "paper", "legacy"])
def test_no_pair_differs_from_zero_observed_loss(mode):
    p = dict(mode=mode, iteration=2, random_state=3, k=3)
    v, local, info = both(X, X, clustering_strategy="1-means", **p)
    for d in v:
        assert info[d]["total_weight"] == 0
        assert not any(info[d]["observed"])
        if mode == "legacy":
            assert v[d] == 1 and np.all(local["local_" + d] == 1)
        else:
            assert math.isnan(v[d]) and np.isnan(local["local_" + d]).all()
            assert info[d]["reason"] == "no_comparable_pairs"
    values, _, stats = both(X, X, clustering_strategy="2-means", **p)
    assert all(v == 1 for v in values.values())
    assert all(
        row["total_weight"] > 0 and row["positive_weight"] == 0
        for row in stats.values()
    )


@pytest.mark.filterwarnings("ignore:Number of distinct clusters")
def test_one_missing_direction():
    x = np.full((6, 1), 2.0)
    y = np.array([0.0, 1.0, 3.0, 1.0, 6.0, 8.0])[:, None]
    values, _, stats = both(
        x,
        y,
        clustering_strategy="2-means",
        k=3,
        walk_num_ratio=0.8,
        iteration=20,
        random_state=42,
    )
    assert math.isnan(values["steadiness"])
    assert stats["steadiness"]["reason"] == "no_comparable_pairs"
    assert 0 <= values["cohesiveness"] <= 1


def test_all_pair_weight_and_rank_origin():
    ids = np.array([[1, 2], [2, 0], [1, 0]])
    assert weighted_snn(ids, False)[0, 1] == 2
    assert weighted_snn(ids, True)[0, 1] == 6
    x = np.array([0.0, 9, 3, 7])[:, None]
    y = np.array([0.0, 9, 4, 7])[:, None]
    v, _, info = both(
        x, y, k=2, random_state=1, iteration=1, clustering_strategy="3-means"
    )
    assert info["steadiness"]["total_weight"] == 3
    assert info["steadiness"]["positive_weight"] == 1
    assert v["steadiness"] == pytest.approx(35 / 36)


def test_sign_before_division_and_integer_fallback():
    top = 2**53
    x = np.array([top, top, 4576])
    y = np.array([top + 1, top - 1, 4576])
    loss, pos = relative_loss(x, y, top + 1, top + 1, np.array([1, 1, 7]), 0.1)
    assert pos.tolist() == [True, False, False]
    assert loss[0] > 0 and loss[1] == loss[2] == 0
    a = csr_matrix(([1, 1], ([0, 1], [1, 0])), shape=(128, 128))
    b = csr_matrix(([1, 1], ([2, 3], [3, 2])), shape=(128, 128))
    assert observed_scales(a, b, 1, 1, 0.1) == [1.0, 1.0]


@pytest.mark.parametrize("n", [4, 4097])
def test_local_repeat_mean_precedes_incident_sum(n):
    log = Registrations(n)
    for i, amount in [(0, 2.0), (0, 0.0), (1, 4.0)]:
        log.add(
            np.array([i, n - 1]),
            np.array([0, 1]),
            np.array([[0, 0], [amount, 0]]),
            np.array([[False, False], [True, False]]),
        )
    strengths, counts = log.finish()
    assert strengths[[0, 1, -1]].tolist() == [1, 4, 5]
    assert counts[[0, 1, -1]].tolist() == [2, 1, 3]


def test_index_auto_alias_and_distinct_noise():
    x = np.arange(100.0)[:, None]
    p = dict(iteration=5, random_state=42)
    a = both(x, x, **p)
    b = both(x, x, **p, k=None, clustering_strategy="dbscan")
    assert a[2] == b[2]
    assert SNCCPU._separate_cluster_labels(np.arange(4), np.array([-1, -1, 0, 0])) == [
        [2, 3],
        [0],
        [1],
    ]
    disjoint = np.array([[2, 3], [2, 3], [0, 1], [0, 1]])
    with pytest.raises(ValueError, match="expand"):
        snc.measure(x[:4], x[:4], k=2, knn_info=(disjoint, disjoint))


@pytest.mark.parametrize(
    "options,exc",
    [
        (dict(k=1), ValueError),
        (dict(mode=None), TypeError),
        (dict(mode="wrong"), ValueError),
        (dict(tie_method="stable"), ValueError),
    ],
)
def test_invalid_options(options, exc):
    with pytest.raises(exc):
        snc.measure(X, Y, **options)
    with pytest.raises(exc):
        ZADU([make_spec("snc", **options)], X)


@pytest.mark.parametrize("n", [4, 4097])
def test_local_sum_preserves_small_contributions(n):
    log = Registrations(n)
    for i in [3, 1, 2]:
        amount = 1.0 if i == 1 else 2.0**-53
        log.add(
            np.array([0, i]),
            np.array([0, 1]),
            np.array([[0, 0], [amount, 0]]),
            np.array([[False, False], [True, False]]),
        )
    strengths, counts = log.finish()
    assert counts[0] == 3
    assert strengths[0] == np.nextafter(1.0, 2.0)
