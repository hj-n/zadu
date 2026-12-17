"""Integration boundaries between logical requests and physical resources."""

import json

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.engine.resources import ResourceKind


@pytest.mark.parametrize("reverse", [False, True])
def test_one_original_prefix_across_seven_metrics(reverse):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(64, 5)), rng.normal(size=(64, 2))
    labels = np.arange(64) % 3
    requests = [
        ("tnc", 20),
        ("ca_tnc", 20),
        ("mrre", 5),
        ("lcmc", 10),
        ("nh", 5),
        ("nd", 20),
        ("proc", 5),
    ]
    if reverse:
        requests.reverse()
    specs = [
        (
            make_spec(name, k=k, tie_method="index")
            if name in {"tnc", "ca_tnc"}
            else make_spec(name, k=k)
        )
        for name, k in requests
    ]
    runner = ZADU(specs, x)
    actual = runner.measure(y, labels)
    info = runner.last_run_info
    json.dumps(info)
    assert [item["effective_params"]["k"] for item in info["metrics"]] == [
        k for _, k in requests
    ]
    assert [item["request_index"] for item in info["metrics"]] == list(range(7))
    neighbors = [
        item for item in info["resources"] if item["kind"] in {"knn", "stable_knn"}
    ]
    assert [(r["space"], r["k"]) for r in neighbors] == [("orig", 20), ("emb", 20)]
    assert neighbors[0]["consumer_indices"] == [
        i for i, (name, _) in enumerate(requests) if name != "nh"
    ]
    assert sum(r["bytes"] for r in info["resources"]) == runner.estimated_cache_bytes
    for spec, result in zip(specs, actual, strict=True):
        assert result == pytest.approx(ZADU([spec], x).measure(y, labels)[0])
    changed = runner.measure(y, np.zeros(len(x), dtype=int) + (np.arange(len(x)) % 2))
    index = next(i for i, (name, _) in enumerate(requests) if name == "nh")
    assert changed[index] != actual[index]
    assert all(
        r["reused"] == (r["space"] == "orig") for r in runner.last_run_info["resources"]
    )


def test_paired_statistics_have_disjoint_lifetimes(monkeypatch):
    x = np.random.default_rng(20).normal(size=(50, 3))
    runner = ZADU(
        [
            make_spec("tnc", k=3, tie_method="index"),
            make_spec("nh", k=4),
            make_spec("lcmc", k=7),
        ],
        x,
    )
    cache = runner._resource_cache
    live = []
    original = cache.arguments_for

    def capture(plan):
        live.append({key.kind for key in cache._values if key.space.value == "pair"})
        return original(plan)

    monkeypatch.setattr(cache, "arguments_for", capture)
    runner.measure(x[:, :2], np.arange(len(x)) % 2)
    assert live == [
        {ResourceKind.RANK_COMPARISONS},
        set(),
        {ResourceKind.NEIGHBOR_STATISTICS},
    ]
