"""Cross-metric contracts for repeated calls, shared resources and collections."""

from collections import Counter

import numpy as np
import pytest

from zadu import ZADU, EmbeddingExecutionError, ExecutionConfig, make_spec
from zadu.registry import METRICS


def _inputs():
    rng = np.random.default_rng(42)
    return (
        rng.normal(size=(64, 8)),
        [rng.normal(size=(64, 2)) for _ in range(3)],
        np.arange(64) % 4,
    )


def _compare(actual, expected):
    for group, reference in zip(actual, expected, strict=True):
        for row, want in zip(group, reference, strict=True):
            if want is None:
                assert row is None
                continue
            assert row.keys() == want.keys()
            for k, v in want.items():
                # Unobserved SnC rows carry NaN, which must be in the same positions.
                np.testing.assert_allclose(
                    row[k], v, rtol=0, atol=1e-12, equal_nan=True
                )


def test_all_metrics_share_one_runner_across_collections():
    x, ys, labels = _inputs()
    options = {
        "snc": dict(iteration=4, random_state=42, clustering_strategy="kmeans", k=5),
        "cadi": dict(random_seed=42, n_triplets=120),
    }
    specs = [make_spec(m.alias, **options.get(m.alias, {})) for m in METRICS]
    runner = ZADU(
        specs, x, return_local=True, execution=ExecutionConfig(embedding_workers=3)
    )
    baseline = [runner.measure(y, labels) for y in ys]
    for i, definition in enumerate(METRICS):
        spec = make_spec(definition.id, **options.get(definition.alias, {}))
        independent = ZADU([spec], x, return_local=True)
        for y, result in zip(ys, baseline, strict=True):
            _compare(independent.measure(y, labels), ([result[0][i]], [result[1][i]]))
    batch = runner.measure_many(ys, labels=labels)
    assert runner.last_run_info["effective_workers"] == 3
    stream = runner.iter_measure_many(iter(ys), labels=labels)
    for i, (wanted, many, item) in enumerate(zip(baseline, batch, stream, strict=True)):
        assert item.index == i
        _compare(many, wanted)
        _compare(item.result, wanted)
    assert runner.last_run_info["stream_complete"]


def test_conditional_resources_are_keyed_by_method_and_parameters():
    x, ys, _ = _inputs()
    profiles = [
        make_spec("dtm", method="chazal", mass=0.25),
        make_spec("kl_div", method="sne", perplexity=5),
        make_spec("kl_div", method="tsne", perplexity=5),
    ]
    density = [
        make_spec("dtm", sigma=0.5),
        make_spec("kl_div", sigma=0.5),
        make_spec("dtm", sigma=0.2),
    ]
    for specs in (profiles, profiles + density, list(reversed(profiles + density))):
        obj = ZADU(specs, x)
        scores = obj.measure(ys[0])
        for s, value in zip(specs, scores, strict=True):
            assert value == pytest.approx(
                ZADU([s], x).measure(ys[0])[0], abs=1e-12, rel=0
            )
        records = obj.last_run_info["resources"]
        assert Counter(r["parameter"] for r in records if r["kind"] == "density") == (
            {0.5: 2, 0.2: 2} if len(specs) > 3 else {}
        )
        assert sum(r["kind"] == "conditional_probabilities" for r in records) == 1


def test_order_k_and_labels_are_isolated_across_shared_rank_requests():
    x, ys, labels = _inputs()
    y = ys[0]
    y[:9] = 0
    specs = [
        make_spec("tnc", k=3),
        make_spec("ca_tnc", k=5),
        make_spec("tnc", k=3, tie_method="index"),
        make_spec("ca_tnc", k=5, tie_method="index"),
        make_spec("nh", k=1),
        make_spec("nh", k=12),
        make_spec("nh", k=1),
        make_spec("mrre", k=8),
        make_spec("mrre", k=8, normalization="paper"),
        make_spec("nd", k=5),
        make_spec("nd", k=5, graph_mode="undirected"),
    ]
    for order in (specs, specs[::-1]):
        shared = ZADU(order, x, return_local=True)
        for label in (labels, np.roll(labels, 5) // 2, labels):
            scores, local = shared.measure(y, label)
            for i, spec in enumerate(order):
                independent = ZADU([spec], x, return_local=True).measure(y, label)
                _compare(([scores[i]], [local[i]]), independent)


def test_external_order_failure_close_and_reuse(tmp_path):
    x, ys, _ = _inputs()
    # Split ties across runs and include a distinct adjacent length.
    x = np.arange(len(x), dtype=float)[:, None]
    x[1, 0] = np.nextafter(1.0, 2.0)
    specs = [
        make_spec("srho"),
        make_spec("nm_stress"),
        make_spec("nm_stress", ties="primary"),
    ]
    cfg = ExecutionConfig(
        pair_order_strategy="external",
        memory_budget="32KiB",
        temporary_directory=str(tmp_path),
        temporary_budget="2MiB",
        embedding_workers=2,
    )
    obj = ZADU(specs, x, execution=cfg)
    expected = ZADU(specs, x).measure(ys[0])
    with pytest.raises(EmbeddingExecutionError) as error:
        obj.measure_many([ys[0], np.zeros_like(ys[1]), ys[2]])
    assert error.value.embedding_index == 1
    assert isinstance(error.value.__cause__, ValueError)
    assert not list(tmp_path.iterdir())
    stream = obj.iter_measure_many(ys)
    try:
        first = next(stream)
        for a, b in zip(first.result, expected, strict=True):
            assert a == pytest.approx(b, abs=1e-12, rel=0)
        assert (
            first.run_info["resources"][-1]["details"]["initial_original_run_count"] > 1
        )
    finally:
        stream.close()
    assert not obj.last_run_info["stream_complete"]
    assert not list(tmp_path.iterdir())
    assert obj.measure(ys[0]) == first.result
    assert not list(tmp_path.iterdir())


def test_full_topographic_order_preserves_narrow_neighborhood_hit(monkeypatch):
    x, ys, labels = _inputs()
    specs = [make_spec("topo", k=None), make_spec("nh", k=5)]
    expected = [ZADU([s], x).measure(ys[0], labels)[0] for s in specs]
    from zadu.measures import neighborhood_hit

    widths = []
    count = neighborhood_hit._hit_counts

    def observed(label, indices):
        widths.append(indices.shape[1])
        return count(label, indices)

    monkeypatch.setattr(neighborhood_hit, "_hit_counts", observed)
    with pytest.raises(MemoryError):
        ZADU(specs, x, execution=ExecutionConfig(memory_budget="32KiB"))
    obj = ZADU(specs, x, execution=ExecutionConfig(memory_budget="64KiB"))
    measured = obj.measure(ys[0], labels)
    for result, reference in zip(measured, expected, strict=True):
        assert result == pytest.approx(reference, abs=1e-12, rel=0)
    assert widths == [5]
    assert obj.last_run_info["planned_peak_bytes"] <= 64 * 1024
