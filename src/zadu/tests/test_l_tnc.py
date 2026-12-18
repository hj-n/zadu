"""Label T&C (Jeon et al., 2024) with DSC and binary CH-A (Jeon et al., 2025)."""

import json
import math

import numpy as np
import pytest

from zadu import ZADU, ExecutionConfig, make_spec
from zadu.measures import label_trustworthiness_and_continuity as metric
from zadu.measures.utils import label_cvms


def line(*values):
    return np.array(values, dtype=float)[:, None]


X = line(0, 1, 2, 1, 2, 3)
Z = line(0, 1, 2, 0, 1, 2)
LABELS = np.repeat(["a", "b"], 3)


def both(x, y, labels, want, **params):
    result = metric.measure(x, y, labels, **params)
    assert result == pytest.approx(
        dict(label_trustworthiness=want[0], label_continuity=want[1]), rel=0, abs=1e-12
    )
    runner = ZADU([make_spec("l_tnc", **params)], x)
    assert runner.measure(y, label=labels) == [result]
    return runner.last_run_info["metrics"][0]["effective_params"]


def test_strict_and_sorted_ties():
    assert both(X, Z, LABELS, (1 / 3, 1)) == dict(
        cvm="dsc", tie_method="strict", dsc_scale="accuracy"
    )
    both(X, Z, LABELS, (5 / 6, 1), tie_method="first_label")
    both(X, Z, LABELS, (2 / 3, 1), dsc_scale="author")
    both(line(0, 4, 5, 7), line(0, 1, 5, 6), [8, 8, 2, 2], (1, 3 / 4))
    both(line(0, 4, 5, 7), line(0, 1, 5, 6), [2, 2, 8, 8], (1, 3 / 4))


def test_author_scale_can_be_negative_in_either_direction():
    x = line(-6, -5, -4, 4, 5, 6)
    y = line(-6, 1, 2, -2, -1, 6)
    both(x, y, LABELS, (1 / 3, 1))
    params = both(x, y, LABELS, (-1 / 3, 1), dsc_scale="author")
    assert params == dict(cvm="dsc", tie_method="first_label", dsc_scale="author")
    both(y, x, LABELS, (1, -1 / 3), tie_method="first_label", dsc_scale="author")


def test_pairwise_means_include_unchanged_pairs():
    y = line(-1, 1, 9, 11, -1, 1)
    x = line(-1, 1, -1, 1, 9, 11)
    labels = np.repeat(["c", "a", "b"], 2)
    both(x, y, labels, (2 / 3, 2 / 3))
    both(x, y, labels, (5 / 6, 5 / 6), tie_method="first_label")
    both(x * 1e-200, y * 1e200, labels, (2 / 3, 2 / 3))


def test_ch_a_binary_coefficient_and_population_sd():
    # T=5.5, W=4, B=1.5. Squared radii are 9/4 twice and 1/4 four times.
    ratio = 1.5 / (6 * math.sqrt(8 / 9))
    target = 2 / (1 + math.exp(-(4.432010535838295 / 2) * ratio * math.exp(ratio))) - 1
    assert target == pytest.approx(0.36532372, abs=5e-9)
    assert label_cvms.ch_a(Z, 3) == 0
    assert metric.measure(X, Z, LABELS, "CH_A") == pytest.approx(
        {"label_trustworthiness": 1 - target, "label_continuity": 1}, abs=1e-12
    )
    for a, b in [(X, Z), (X * 1e200, Z * 1e-200), (X + 2**52, Z + 2**52)]:
        assert both(a, b, LABELS, (1 - target, 1), cvm="ch_a") == {"cvm": "ch_a"}
        both(b, a, LABELS, (1, 1 - target), cvm="ch_a")


def test_ch_a_competing_losses_and_rng_state():
    x = line(0, 1, 2, 1, 2, 3, 3, 4, 5)
    y = line(1, 2, 3, 0, 1, 2, 3, 4, 5)
    labels = np.repeat([10, -2, 7], 3)
    before = np.random.get_state()
    direct = metric.measure(x, y, labels, cvm="ch_a")
    assert list(direct.values()) == pytest.approx([0.94665781] * 2, abs=5e-9)
    both(x, x, labels, (1, 1), cvm="ch_a")
    both(x[::-1], y[::-1], labels[::-1], tuple(direct.values()), cvm="ch_a")
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_ch_a_singleton_zero_within_and_saturation():
    # Unequal constant groups have W=0 and nonconstant squared radii.
    x = line(0, 0, 1)
    both(x, x, [0, 0, 1], (1, 1), cvm="ch_a")
    both(line(-1e308, -1e308, 1e308), x, [0, 0, 1], (1, 1), cvm="ch_a")
    almost = line(-1, -1, 1, np.nextafter(1.0, 2.0))
    assert label_cvms.ch_a(almost, 2) == 1
    # The tiny axis separates radii that look identical after rescaling.
    extreme = np.array([[-1e200, 0], [-1e200, 0], [1e200, 0], [1e200, 1e-200]])
    assert label_cvms.ch_a(extreme, 2) == 1


@pytest.mark.parametrize("space", ["original", "embedding"])
def test_ch_a_undefined_pair_reports_space_and_labels(space):
    flat = line(-1, 1, -1, 1, 7)
    valid = line(0, 1, 2, 5, 7)
    x, y = (flat, valid) if space == "original" else (valid, flat)
    labels = np.array(["u", "u", "v", "v", "w"], dtype=object)
    message = rf"{space}.*'u', 'v'.*squared radii"
    with pytest.raises(ValueError, match=message):
        metric.measure(x, y, labels, cvm="ch_a")
    with pytest.raises(ValueError, match=message):
        ZADU([make_spec("l_tnc", cvm="ch_a")], x).measure(y, labels)


@pytest.mark.parametrize(
    "params,error,message",
    [
        ({"cvm": "ch_btw"}, ValueError, "ch_a.*0.5.4"),
        ({"cvm": "strict"}, ValueError, "cvm"),
        ({"cvm": None}, TypeError, "cvm"),
        ({"dsc_scale": None}, TypeError, "dsc_scale"),
        ({"dsc_scale": "paper"}, ValueError, "dsc_scale"),
        ({"tie_method": "index"}, ValueError, "tie_method"),
        ({"tie_method": None}, TypeError, "tie_method"),
        ({"dsc_scale": "author", "tie_method": "strict"}, ValueError, "first_label"),
        ({"cvm": "ch_a", "tie_method": "strict"}, ValueError, "DSC"),
        ({"cvm": "ch_a", "dsc_scale": "accuracy"}, ValueError, "DSC"),
    ],
)
def test_bad_options_rejected_before_computation(params, error, message):
    with pytest.raises(error, match=message):
        metric.measure(X, Z, LABELS, **params)
    with pytest.raises(error, match=message):
        ZADU([make_spec("l_tnc", **params)], X)


def test_mixed_requests_and_repeated_embeddings():
    options = [
        {},
        {"cvm": "ch_a"},
        {"dsc_scale": "author"},
        {"tie_method": "first_label"},
        {},
    ]
    runner = ZADU(
        [make_spec("l_tnc", **p) for p in options],
        X,
        execution=ExecutionConfig(embedding_workers=2),
    )
    ys = [Z, X, Z]
    results = runner.measure_many(ys, LABELS)
    assert results == [[metric.measure(X, y, LABELS, **p) for p in options] for y in ys]
    json.dumps(runner.last_run_info)


def _pair_status(runner):
    return [m["l_tnc"]["original_pairs"] for m in runner.last_run_info["metrics"]]


def test_original_scores_are_scoped_to_label_order_and_policy():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(27, 8))
    y = rng.normal(size=(27, 2))
    labels = np.repeat(["a", "b", "c"], 9)
    options = [
        {},
        {"tie_method": "first_label"},
        {"dsc_scale": "author"},
        {"cvm": "ch_a"},
        {},
    ]
    runner = ZADU([make_spec("l_tnc", **p) for p in options], x)
    snapshot = x.copy()
    x[:] = 0
    for step, expected in enumerate(["built", "reused", "built", "built"]):
        if step == 2:
            labels[0], labels[-1] = labels[-1], labels[0]
        if step == 3:
            labels[:] = np.array(["c", "b", "a"])[
                np.unique(labels, return_inverse=True)[1]
            ]
        y = y[::-1]
        assert runner.measure(y, labels) == [
            metric.measure(snapshot, y, labels, **params) for params in options
        ]
        assert _pair_status(runner) == [expected] * 4 + ["reused"]


def test_ch_a_error_does_not_publish_partial_cache():
    x = line(0, 3, 5, 6, 8, 10)
    labels = np.repeat(np.arange(3), 2)
    runner = ZADU([make_spec("l_tnc", cvm="ch_a")], x)
    bad = line(0, 3, 6, 6, 9, 9)
    for expected in ["built", "reused"]:
        with pytest.raises(ValueError, match=r"embedding space for labels \(1, 2\)"):
            runner.measure(bad, labels)
        assert runner.measure(x, labels) == [metric.measure(x, x, labels, cvm="ch_a")]
        assert _pair_status(runner) == [expected]


@pytest.mark.parametrize(
    "params", [{}, {"tie_method": "first_label"}, {"dsc_scale": "author"}]
)
def test_batched_pair_scores_match_pairwise_intervals(monkeypatch, params):
    rng = np.random.default_rng(12)
    labels = np.repeat([3, 1, 7, 0], [8, 7, 9, 10])
    x = rng.normal(size=(len(labels), 11))
    y = rng.normal(size=(len(labels), 2))
    # Equal centers and large offsets trigger the dense ambiguity fallback.
    for orig in [x, x * 1e-250, x * 1e250, x + 1e10, x * 0]:
        with monkeypatch.context() as m:
            m.setattr(metric, "_MAX_CLASSES", 2)
            expected = metric.measure(orig, y, labels, **params)
            runner = ZADU([make_spec("l_tnc", **params)], orig)
            assert runner.measure(y, labels) == [expected]
            assert _pair_status(runner) == ["uncached"]
        assert metric.measure(orig, y, labels, **params) == expected


def test_cache_disabled_with_explicit_budget():
    runner = ZADU([make_spec("l_tnc")], X, max_memory_bytes=1024**2)
    for _ in range(2):
        assert runner.measure(Z, LABELS) == [metric.measure(X, Z, LABELS)]
        assert _pair_status(runner) == ["uncached"]


def test_parallel_embeddings_build_original_only_once(monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 8))
    ys = [rng.normal(size=(100, 2)) for _ in range(6)]
    labels = np.arange(len(x)) % 5
    expected = [[metric.measure(x, y, labels)] for y in ys]
    original = metric.pairwise_hits
    calls = []

    def counted(points, *args):
        calls.append(points.shape[1])
        return original(points, *args)

    monkeypatch.setattr(metric, "pairwise_hits", counted)
    runner = ZADU(
        [make_spec("l_tnc")], x, execution=ExecutionConfig(embedding_workers=3)
    )
    assert runner.measure_many(ys, labels) == expected
    assert calls.count(8) == 1
    assert calls.count(2) == len(ys)


@pytest.mark.parametrize("policy", ["strict", "first_label"])
def test_blocked_pair_comparisons_resolve_near_ties(monkeypatch, policy):
    from zadu.kernels import dsc

    # Competing centroids differ by half an ulp. Resolve both sides and exact ties.
    x = line(0, 2, 1, np.nextafter(1.0, 2.0), 3, 5)
    labels = np.repeat([0, 1, 2], 2)
    groups = np.split(np.arange(6), 3)
    monkeypatch.setattr(
        dsc, "iter_row_blocks", lambda n, _: [slice(i, i + 1) for i in range(n)]
    )
    hits = dsc.pairwise_hits(x, labels, groups, policy)
    assert hits is not None
    for i in range(3):
        for j in range(i + 1, 3):
            rows = np.concatenate((groups[i], groups[j]))
            mask = dsc.centroid_hits(
                x[rows], (labels[rows] == j).astype(np.intp), policy
            )
            assert hits[i, j] == mask[:2].sum()
            assert hits[j, i] == mask[2:].sum()
