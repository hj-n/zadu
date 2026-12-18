"""Contracts for the shared request interpreter."""

import inspect

import numpy as np
import pytest

from zadu import MEASURE, ZADU, make_spec
from zadu.engine.resolve import resolve_metric, resolve_specs
from zadu.measures import topographic_product
from zadu.registry import METRICS


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.alias)
def test_effective_defaults_follow_direct_function(metric):
    expected = {
        key: param.default
        for key, param in inspect.signature(metric.load().measure).parameters.items()
        if key in metric.user_params
    }
    if metric.alias == "c_evm":
        expected = {"measure": "arand", "clustering": "kmeans", "clustering_args": None}
    if metric.alias == "kl_div":
        expected = {"method": "density", "sigma": 0.1}
    if metric.alias == "dtm":
        expected = {"method": "topoae", "sigma": 0.1}
    if metric.alias == "ivm":
        expected = {"measure": "silhouette"}
    if metric.alias == "l_tnc":
        expected.update(tie_method="strict", dsc_scale="accuracy")
    if metric.alias == "snc":
        expected["k"] = 12
    if metric.alias == "cadi":
        expected["n_triplets"] = 6000
    for name in (metric.alias, metric.id, MEASURE(metric.id)):
        request = resolve_metric({"id": name}, 150)
        assert request.params == expected
        assert request.supplied == frozenset()
        assert request.definition is metric


def test_auto_widths_are_resolved_before_planning():
    x = np.random.default_rng(42).normal(size=(150, 3))
    runner = ZADU([make_spec("snc"), make_spec("snc", k=None)], x)
    assert [r.params["k"] for r in runner._metrics] == [12, 12]
    assert runner._metrics[1].supplied == {"k"}
    assert runner.knn_both_k == 12
    assert (
        runner._execution_plan.snc_plan.graph_bytes[0]
        == runner._execution_plan.snc_plan.graph_bytes[1]
    )
    y = x[:, :2]
    specs = [make_spec("topo", k=None), make_spec("topo", k=149), make_spec("topo")]
    runner = ZADU(specs, x)
    assert [r.params["k"] for r in runner._metrics] == [149, 149, 20]
    specs[0]["params"]["k"] = 10
    runner.spec_list[0]["params"]["k"] = 10
    scores = runner.measure(y)
    assert scores[0] == scores[1]
    assert scores[0] == pytest.approx(topographic_product.measure(x, y, k=None))


@pytest.mark.parametrize(
    "name,params,error",
    [
        ("nh", {"k": True}, TypeError),
        ("tnc", {"k": None}, TypeError),
        ("snc", {"n_jobs": False}, TypeError),
        ("cadi", {"n_triplets": -1}, ValueError),
        ("dtm", {"sigma": np.inf}, ValueError),
        ("kl_div", {"sigma": None}, TypeError),
        ("snc", {"clustering_strategy": "0-means"}, ValueError),
        ("ivm", {"measure": "arand"}, ValueError),
        ("c_evm", {"clustering": "invalid"}, ValueError),
        ("l_tnc", {"cvm": "unavailable"}, ValueError),
        ("tnc", {"tie_method": "stable"}, ValueError),
        ("dtm", {"method": "chazal"}, ValueError),
    ],
)
def test_bad_options_and_unimplemented_paths_stay_closed(name, params, error):
    with pytest.raises(error):
        resolve_specs([make_spec(name, **params)], 150)
