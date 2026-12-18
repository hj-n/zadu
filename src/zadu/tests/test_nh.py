"""Regression cases for Neighborhood Hit and its projected neighbor table."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.measures import neighborhood_hit as nh
from zadu.measures.utils import knn


def both(y, labels, k):
    scores, local = nh.measure(y, labels, k=k, return_local=True)
    spec = make_spec("nh", k=k, tie_method="index")
    x = np.zeros((len(y), 2))
    (other,), (rows,) = ZADU([spec], x, return_local=True).measure(y, label=labels)
    assert scores == other
    np.testing.assert_array_equal(
        local["local_neighborhood_hit"], rows["local_neighborhood_hit"]
    )
    return scores["neighborhood_hit"], local["local_neighborhood_hit"]


@pytest.mark.parametrize(
    "method,error",
    [
        ("expected", ValueError),
        ("stable", ValueError),
        ("Index", ValueError),
        (None, TypeError),
        (False, TypeError),
    ],
)
def test_bad_tie_policy(method, error):
    y = np.arange(6)[:, None]
    with pytest.raises(error, match="tie_method"):
        nh.measure(y, y[:, 0], k=1, tie_method=method)
    with pytest.raises(error, match="tie_method"):
        ZADU([make_spec("nh", k=1, tie_method=method)], y)


def test_tied_cutoff_uses_index_and_keeps_duplicates():
    y = np.array([0, 1, -1])[:, None]
    labels = np.array(["cat", "cat", "dog"])
    assert both(y, labels, 1)[0] == 2 / 3
    order = [0, 2, 1]
    assert both(y[order], labels[order], 1)[0] == 1 / 3
    score, local = both(np.zeros_like(y), labels, 1)
    assert score == 2 / 3
    np.testing.assert_array_equal(local, [1, 1, 0])


@pytest.mark.parametrize(
    "y,want",
    [
        ([[0, 0], [1, 2.0**-28], [1, 0], [2, 1], [3, 1]], [1, 0, 0, 1, 1]),
        ([[0], [3e-190], [1e-190], [5e-190], [9e-190]], [1, 0, 1, 1, 1]),
    ],
)
def test_near_tie_and_underflow(y, want):
    score, local = both(np.asarray(y), np.array([0, 1, 0, 1, 1]), 1)
    np.testing.assert_array_equal(local, want)
    assert score == sum(want) / 5


@pytest.mark.parametrize("k", [1, 2, 4])
def test_class_extremes(k):
    y = np.arange(5)[:, None]
    for labels, value in [(np.ones(5), 1), (np.arange(5), 0)]:
        score, local = both(y, labels, k)
        assert score == value
        np.testing.assert_array_equal(local, np.full(5, value))


def test_full_neighborhood_is_unadjusted_and_point_weighted():
    y = np.arange(10)[:, None]
    score, rows = both(y, np.array([0] * 9 + [1]), 9)
    assert score == 4 / 5
    np.testing.assert_array_equal(rows, [8 / 9] * 9 + [0])


def test_wide_cache_and_legacy_pair():
    y = np.array([0, 1, 3, 7])[:, None]
    ids = knn.knn(y, 2).astype(np.uint32)
    for cache in [
        dict(knn_info=ids),
        dict(knn_emb_info=ids),
        dict(knn_info=(ids[::-1], ids)),
    ]:
        assert nh.measure(y, np.zeros(4), 1, **cache) == {"neighborhood_hit": 1.0}
        score, local = nh.measure(
            y, np.array([0, 0, 1, 1]), 1, return_local=True, **cache
        )
        assert score == {"neighborhood_hit": 0.75}
        np.testing.assert_array_equal(local["local_neighborhood_hit"], [1, 1, 0, 1])
    with pytest.raises(ValueError, match="pair"):
        nh.measure(y, np.ones(4), 1, (ids,))
    with pytest.raises(ValueError, match="only one"):
        nh.measure(y, np.ones(4), 1, ids, ids)
    with pytest.raises(ValueError, match="index order"):
        nh.measure(y, np.ones(4), 1, ids[:, ::-1])


def test_only_projected_neighbors_are_shared_and_labels_are_recounted():
    y = np.array([0, 1, 3, 7])[:, None]
    ks = (1, 2, 1)
    specs = [make_spec("nh", k=k) for k in ks]
    runner = ZADU(specs, np.zeros_like(y), return_local=True)
    for labels in [np.array([0, 0, 1, 1]), np.zeros(4), np.arange(4)]:
        scores, local = runner.measure(y, label=labels)
        for i, k in enumerate(ks):
            g, rows = nh.measure(y, labels, k=k, return_local=True)
            assert scores[i] == g
            np.testing.assert_array_equal(
                local[i]["local_neighborhood_hit"], rows["local_neighborhood_hit"]
            )
            assert runner.last_run_info["metrics"][i]["effective_params"] == {
                "k": k,
                "tie_method": "index",
            }
        (resource,) = runner.last_run_info["resources"]
        assert resource["kind"] == "knn" and resource["space"] == "emb"
        assert resource["k"] == 2 and resource["consumer_count"] == 3


def test_block_counting_preserves_row_alignment(monkeypatch):
    y = np.array([0, 1, 3, 7])[:, None]
    labels = np.array(["a", "a", "b", "b"])
    monkeypatch.setattr(
        nh, "iter_row_blocks", lambda n, size: [slice(0, 1), slice(1, 3), slice(3, 4)]
    )
    score, local = both(y, labels, 2)
    assert score == 3 / 8
    np.testing.assert_array_equal(local, [0.5, 0.5, 0, 0.5])
