"""Signed prefix averages from Bauer & Pawelzik (1992), equations 3.3-3.12."""

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.engine.resources import TopographicProductStatistics
from zadu.measures import topographic_product as tp

KEY = "topographic_product"


def col(*vals):
    return np.array(vals, dtype=np.float64)[:, None]


def check(x, y, expected):
    specs = [make_spec("topo", k=k) for k in range(1, len(x))]
    specs.append(make_spec(KEY, k=None, ties="index"))
    obj = ZADU(specs, x, return_local=True)
    scores, local = obj.measure(y)
    assert all(v is None for v in local)
    assert scores[-1] == scores[-2]
    for k, target in enumerate(expected, 1):
        want = {KEY: pytest.approx(target, abs=1e-12, rel=0)}
        assert tp.measure(x, y, k=k) == want
        assert scores[k - 1] == want
    assert tp.measure(x, y, k=None, ties="index") == {
        KEY: pytest.approx(expected[-1], abs=1e-12, rel=0)
    }
    details = obj.last_run_info["resources"][-1]["details"]
    assert details["n"] == len(x) and details["ties"] == "index"
    assert details["requested_ks"] == list(range(1, len(x)))


def test_cutoff_sign_and_cancellation():
    x = col(0, 1, 3, 4)
    check(
        x,
        col(0, 3, 8, 1),
        [0.0972360511268795, -0.040825751965606144, -0.02721716797707076],
    )
    check(x, col(0, 4, 3, 1), [0] * 3)
    check(col(1, 10), col(9, 0), [0])


def test_row_index_breaks_ties():
    x, y = col(0, 1, 2), col(0, 1, 3)
    check(x, y, [0, 0])
    check(x[::-1], y[::-1], [-math.log(2) / 6, -math.log(2) / 12])


@pytest.mark.parametrize(
    "tiny,huge,target",
    [
        (1e-200, 1e200, 306.64514163631674),
        (1e-155, 1e154, 236.800060482164),
        (1, 1e300, 229.89230520318188),
    ],
)
def test_extreme_ratios(tiny, huge, target):
    with np.errstate(all="raise"):
        check(col(0, tiny, huge), col(0, 3, 1), [target, target / 2])


def test_distinct_large_integers_and_independent_changes_of_units():
    x, y = col(0, 1, 3, 4), col(0, 3, 8, 1)
    target = tp.measure(x, y, 1)[KEY]
    for a, b in [(x.astype(np.int64) + 2**60, y), (x * 1e250, y * 1e-250)]:
        assert tp.measure(a, b, 1)[KEY] == pytest.approx(target, abs=1e-12, rel=0)
        assert ZADU([make_spec("topo", k=1)], a).measure(b)[0][KEY] == pytest.approx(
            target, abs=1e-12, rel=0
        )


def test_default_and_full_rank_reuse():
    x = np.arange(75.0)[:, None]
    y = np.cos(x)
    obj = ZADU(
        [
            make_spec("topo"),
            make_spec("topo", k=None),
            make_spec("topo", k=74),
            make_spec("topo", k=20),
        ],
        x,
        execution=ExecutionConfig(memory_budget="64KiB"),
    )
    for v in [y, y[::-1]]:
        default, full, last, twenty = obj.measure(v)
        assert default == twenty and full == last
        assert default[KEY] == pytest.approx(tp.measure(x, v)[KEY], abs=1e-12, rel=0)
        assert full[KEY] == pytest.approx(tp.measure(x, v, None)[KEY], abs=1e-12, rel=0)
        r = obj.last_run_info["resources"][-1]
        assert (
            r["details"]["requested_ks"] == [20, 74] and r["details"]["block_count"] > 1
        )
        assert r["consumer_indices"] == [0, 1, 2, 3]


def test_options_and_malformed_caches():
    x, y = col(0, 1, 3, 4), col(0, 3, 8, 1)
    for params in [
        {},
        {"k": 0},
        {"k": 4},
        {"k": False},
        {"k": 1.5},
        {"k": 1, "ties": "expected"},
        {"k": 1, "ties": None},
    ]:
        with pytest.raises((ValueError, TypeError)):
            tp.measure(x, y, **params)
        with pytest.raises((ValueError, TypeError)):
            ZADU([make_spec("topo", **params)], x)
    u, v = cdist(x, x), cdist(y, y)
    ids = np.argsort(u, axis=1)[:, 1:]
    for bad in (u[:-1], u + 1, np.triu(u), -u, u * np.nan):
        with pytest.raises(ValueError):
            tp.measure(x, y, 2, (bad, v))
    for bad in (ids[:, :1], ids * 0, -ids, ids.astype(float), ids[:-1]):
        with pytest.raises((ValueError, TypeError)):
            tp.measure(x, y, 2, (u, v), (bad, ids))
    # A matrix captures rounded lengths and may have different ties.
    x, y = col(0, 1e-200, 1e200), col(0, 3, 1)
    assert tp.measure(x, y, 1, (abs(x - x.T), abs(y - y.T)))[KEY] == pytest.approx(
        306.7606661664101, abs=1e-12, rel=0
    )


def test_geodesic_duplicates_despite_rounded_positive_arc():
    x = np.array([[0.3, 0.14, 1.0], [0.3, 0.14, 2.0], [0.5, 0.9, 3.0]])
    with pytest.raises(ValueError, match="zero-distance original-space"):
        ZADU([make_spec("topo", k=1)], x, geodesic=True).measure(col(1, 2, 3))


def test_cache_provenance_and_conflicts():
    x, y = col(0, 1, 3, 4), col(0, 3, 8, 1)
    stats = TopographicProductStatistics(np.array([0.1]), 1, 4, n=4)
    assert tp.measure(x, y, 1, topographic_product_statistics=stats)[KEY] == 0.1
    with pytest.raises(ValueError, match="sample count"):
        tp.measure(x[:3], y[:3], 1, topographic_product_statistics=stats)
    with pytest.raises(ValueError, match="only one"):
        tp.measure(
            x, y, 1, (cdist(x, x), cdist(y, y)), topographic_product_statistics=stats
        )
    wrong = np.argsort(cdist(x, x), axis=1)[:, 1:][:, ::-1]
    with pytest.raises(ValueError, match="index order"):
        tp.measure(x, y, 1, knn_info=(wrong, wrong))
