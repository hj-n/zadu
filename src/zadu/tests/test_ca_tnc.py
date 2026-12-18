"""Class-aware T&C must rank all candidates before filtering penalties."""

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.kernels.tnc import EXPECTED_CELL_BYTES
from zadu.measures import class_aware_trustworthiness_continuity as ca
from zadu.measures import trustworthiness_continuity as tnc
from zadu.measures.utils.knn import knn_with_ranking


def _overlap():
    # The boundary groups at anchor 0 are {1,2,3,4} and {2,3,4,5}.
    return (
        np.array([0, 1, 1, 1, 1, 2, 2])[:, None],
        np.array([0, 2, 1, 1, 1, 1, 2])[:, None],
        np.array([1, 1, 1, 0, 1, 2, 2]),
    )


def test_label_filter_does_not_change_peer_counts():
    x, y, labels = _overlap()
    scores, local = ca.measure(x, y, labels, 2, return_local=True)
    # Exact sums over shared priority orders of the six candidates.
    assert local["local_ca_trustworthiness"][0] == pytest.approx(317 / 420)
    assert local["local_ca_continuity"][0] == pytest.approx(313 / 420)
    _, fixed = ca.measure(x, y, labels, 2, return_local=True, tie_method="index")
    assert fixed["local_ca_trustworthiness"][0] == pytest.approx(6 / 7)
    assert fixed["local_ca_continuity"][0] == pytest.approx(4 / 7)
    order = [3, 5, 0, 6, 2, 4, 1]
    result, rows = ca.measure(x[order], y[order], labels[order], 2, return_local=True)
    assert result == pytest.approx(scores)
    for key in rows:
        np.testing.assert_array_equal(rows[key], local[key][order])


@pytest.mark.parametrize("method", ["expected", "index"])
def test_large_k_and_labels(method):
    x = np.array([0, 1, 3, 7, 15, 31])[:, None]
    y = np.array([0, 3, 7, 15, 31, 1])[:, None]
    labels = np.array(list("AAABBB"))
    specs = [make_spec("ca_tnc", k=k, tie_method=method) for k in (3, 4)]
    scores = ZADU(specs, x).measure(y, labels)
    for k in (3, 4):
        assert ca.measure(x, y, labels, k, tie_method=method) == scores[k - 3]
    assert scores[1] == pytest.approx(
        dict(ca_trustworthiness=1 / 3, ca_continuity=2 / 3)
    )
    with pytest.raises(ValueError, match="n - 2"):
        ca.measure(x, y, labels, 5, tie_method=method)
    with pytest.raises(ValueError, match="n - 2"):
        ZADU([make_spec("ca_tnc", k=5, tie_method=method)], x)
    with pytest.raises(ValueError, match="distinct class"):
        ZADU(specs, x).measure(y, np.zeros(6))
    with pytest.raises(ValueError, match="distinct class"):
        ca.measure(x, y, np.zeros(6), 2, tie_method=method)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_ranking_with_different_widths_and_new_labels(reverse):
    x, y, labels = _overlap()
    requests = [("tnc", 2), ("ca_tnc", 4), ("tnc", 5), ("ca_tnc", 2), ("ca_tnc", 4)]
    if reverse:
        requests.reverse()
    specs = [make_spec(name, k=k) for name, k in requests]
    budget = len(x) * (4 * 16 + EXPECTED_CELL_BYTES)
    runner = ZADU(
        specs, x, return_local=True, execution=ExecutionConfig(memory_budget=budget)
    )
    previous = None
    for current in (labels, np.arange(len(x))):
        scores, local = runner.measure(y, current)
        if previous is not None:
            assert previous != scores
        previous = scores
        for j, (name, k) in enumerate(requests):
            pair = (
                ca.measure(x, y, current, k, return_local=True)
                if name == "ca_tnc"
                else tnc.measure(x, y, k, return_local=True)
            )
            assert pair[0] == scores[j]
            for key, rows in pair[1].items():
                np.testing.assert_array_equal(rows, local[j][key])
        (resource,) = runner.last_run_info["resources"]
        assert resource["kind"] == "expected_tnc"
        assert resource["consumer_count"] == 5 and resource["released"]
        assert resource["bytes"] == runner.estimated_cache_bytes == len(x) * 4 * 16
        details = resource["details"]
        assert details["ordinary_ks"] == [2, 5]
        assert details["class_aware_ks"] == [2, 4]
        assert details["block_rows"] == 1
        assert runner._execution_plan.rank_comparison_plan is None


def test_labelled_batch_and_mixed_policies():
    x, y, labels = _overlap()
    specs = [make_spec("ca_tnc", k=2), make_spec("ca_tnc", k=2, tie_method="index")]
    runner = ZADU(specs, x)
    projections = [y, x, y[::-1].copy()]
    expected = [
        [ca.measure(x, z, labels, **s["params"]) for s in specs] for z in projections
    ]
    assert runner.measure_many(projections, labels=labels) == expected
    assert [
        r.result for r in runner.iter_measure_many(projections, labels=labels)
    ] == expected
    ids = knn_with_ranking(x, 4) + knn_with_ranking(y, 4)
    with pytest.raises(ValueError, match="tie_method"):
        ca.measure(x, y, labels, 2, knn_ranking_info=ids)
    assert ca.measure(x, y, labels, 2, ids, tie_method="index") == expected[0][1]


@pytest.mark.parametrize("method,error", [("stable", ValueError), (None, TypeError)])
def test_invalid_tie_method(method, error):
    x, y, labels = _overlap()
    with pytest.raises(error, match="tie_method"):
        ca.measure(x, y, labels, 2, tie_method=method)
    with pytest.raises(error, match="tie_method"):
        ZADU([make_spec("ca_tnc", k=2, tie_method=method)], x)
