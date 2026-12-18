"""Reusing requests and moving configured NumPy runners between processes."""

import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from zadu import MEASURE, ZADU, ExecutionConfig, make_spec


def _data(n):
    rng = np.random.default_rng(42)
    return rng.normal(size=(n, 6)), rng.normal(size=(n, 2)), np.arange(n) % 4


def test_reuse_resolves_automatic_parameters_for_the_new_sample_count():
    specs = [
        make_spec("snc", random_state=42),
        make_spec("snc", random_state=42, k=None),
        make_spec("snc", random_state=42, k=8),
        make_spec("cadi", random_seed=42),
        make_spec("cadi", random_seed=42, n_triplets=0),
        make_spec("cadi", random_seed=42, n_triplets=2560),
        make_spec("topo", k=None),
    ]
    first = ZADU(specs, _data(64)[0])
    x, y, labels = _data(100)
    reused = ZADU(first.spec_list, x)
    fresh = ZADU(specs, x)
    np.testing.assert_equal(reused.measure(y, labels), fresh.measure(y, labels))
    details = reused.last_run_info["metrics"]
    assert [m["supplied_params"] for m in details] == [
        sorted(spec["params"]) for spec in specs
    ]
    params = [m["effective_params"] for m in details]
    assert [p["k"] for p in params[:3]] == [10, 10, 8]
    assert [p["n_triplets"] for p in params[3:6]] == [4000, 4000, 2560]
    assert params[-1]["k"] == 99


def test_reusable_specs_are_isolated_from_nested_inputs_and_the_plan():
    args = {"n_clusters": 4}
    runner = ZADU(
        [{"id": MEASURE.TNC}, make_spec("c_evm", clustering_args=args)], _data(64)[0]
    )
    args["n_clusters"] = 2
    assert runner.spec_list == [
        make_spec(MEASURE.TNC),
        make_spec(MEASURE.C_EVM, clustering_args={"n_clusters": 4}),
    ]
    runner.spec_list[1]["params"]["clustering_args"]["n_clusters"] = 3
    assert runner._metrics[1].params["clustering_args"]["n_clusters"] == 4


def _pickle_copy(runner):
    return pickle.loads(pickle.dumps(runner))


@pytest.mark.parametrize("copy_runner", [deepcopy, _pickle_copy])
@pytest.mark.parametrize("used", [False, True])
def test_runner_copy_preserves_plan_caches_and_random_stream(copy_runner, used):
    x, y, labels = _data(64)
    runner = ZADU(
        [
            make_spec("tnc", k=5),
            make_spec("l_tnc"),
            make_spec("nh", k=5),
            make_spec("lcmc", k=5),
            make_spec("cadi", random_seed=np.random.default_rng(3)),
        ],
        x,
        return_local=True,
        execution=ExecutionConfig(backend="numpy", embedding_workers=2),
    )
    if used:
        runner.measure(y, labels)
    runner.spec_list[0]["params"]["k"] = 7
    clone = copy_runner(runner)
    assert clone.execution == runner.execution
    assert clone.last_run_info == runner.last_run_info
    assert clone.spec_list[0]["params"]["k"] == 7
    assert clone._metrics[0].params["k"] == 5
    with pytest.raises(TypeError):
        clone._metrics[0].params["k"] = 9
    assert not np.shares_memory(clone.orig, runner.orig)
    assert not clone.orig.flags.writeable
    assert not clone.orig_knn_indices.flags.writeable
    assert clone._label_pairs.lock is not runner._label_pairs.lock
    if used:
        assert not clone.emb_knn_indices.flags.writeable
        assert clone._label_pairs.entries
    np.testing.assert_equal(clone.measure(y, labels), runner.measure(y, labels))


def test_spawn_worker_accepts_a_used_runner():
    x, y, labels = _data(64)
    runner = ZADU(
        [make_spec(name) for name in ("tnc", "ca_tnc", "l_tnc", "dtm", "kl_div")],
        x,
    )
    expected = runner.measure(y, labels)
    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        result = pool.submit(runner.measure, y, labels).result(timeout=60)
    for actual, reference in zip(result, expected, strict=True):
        assert actual == pytest.approx(reference, rel=0, abs=1e-12)
