"""Fixed partitions, fitting stability and per-embedding sharing."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.engine.resolve import resolve_metric
from zadu.measures import clustering_and_external_validation_measure as evm

KEYS = ("arand", "ami", "nmi", "vmeasure")


@pytest.fixture(params=["direct", "runner"])
def evaluate(request):
    def run(y, labels, key="arand", args=None, **kwargs):
        y = np.array(y, dtype=float).reshape(len(labels), -1)
        p = dict(measure=key, clustering="dbscan", clustering_args=args, **kwargs)
        if request.param == "direct":
            values, info = evm.measure(y, labels, **p, return_info=True)
        else:
            obj = ZADU([make_spec("c_evm", **p)], y)
            values = obj.measure(y, label=labels)[0]
            info = obj.last_run_info["metrics"][0]["partition"]
        assert list(values) == ["dbscan_" + key]
        return values["dbscan_" + key], info

    return run


@pytest.mark.parametrize("key", KEYS)
def test_predicted_noise_only(evaluate, key):
    y = [0, 0, 1, 1, 5, 10]
    labels = [-1, -1, 0, 0, 1, 0]
    args = dict(eps=0.1, min_samples=2)
    result, info = evaluate(y, labels, key, args)
    assert result == 1
    assert info == dict(
        total_rows=6,
        noise_count=2,
        retained_rows=4,
        retained_classes=2,
        retained_fraction=4 / 6,
        fit_reused=False,
    )
    other, info = evaluate(y, labels, key, args, noise_policy="as_cluster")
    assert other < 1 and info["retained_rows"] == 6 and info["noise_count"] == 2
    assert info["retained_classes"] == 3 and info["retained_fraction"] == 1


def test_exclusion_domain(evaluate):
    with pytest.raises(ValueError, match="no rows"):
        evaluate([0, 2, 4, 6], [0, 1, 0, 1])
    with pytest.raises(ValueError, match="two reference classes"):
        evaluate([0, 0, 0, 0, 0, 3], [0, 0, 0, 0, 0, 1])
    for key in KEYS:
        value, info = evaluate(
            [0, 2, 4, 6], [0, 1, 0, 1], key, noise_policy="as_cluster"
        )
        assert value == 0 and info["noise_count"] == 4
        value, _ = evaluate([0] * 5, [0, 1, 0, 1, 0], key)
        assert value == 0


@pytest.mark.parametrize("algorithm", ["auto", "kd_tree", "brute"])
def test_translated_and_scaled_radius(evaluate, algorithm):
    y = np.array([0, 1, 2, 4, 6, 16, 17, 18, 20, 22]) / 16
    for scale in [1.0, 1e-200, 1e200]:
        v, _ = evaluate(
            (y + 1e9) * scale,
            [0] * 5 + [1] * 5,
            args=dict(eps=0.5 * scale, algorithm=algorithm),
        )
        assert v == 1


def test_mixed_scale_radius(evaluate):
    v, _ = evaluate(
        [0.0, 1e-302, 1e100, 1e100], [0, 0, 1, 1], args=dict(eps=1e-300, min_samples=2)
    )
    assert v == 1


def test_ami_nearly_all_singletons(evaluate):
    n = 3000
    y = np.arange(n)
    args = dict(eps=0.1, min_samples=1)
    assert evaluate(y, y, "ami", args, average_method="min")[0] == 1
    first = np.maximum(1, y)
    last = np.minimum(n - 2, y)
    assert evaluate(first, y, "ami", args)[0] == 0
    ami, _ = evaluate(first, last, "ami", args)
    assert ami == pytest.approx(-1 / 4498499, rel=0, abs=1e-15)
    with pytest.raises(ValueError, match="denominator"):
        evaluate(first, y, "ami", args, average_method="min")


@pytest.mark.parametrize("key", ["nmi", "ami"])
@pytest.mark.parametrize("average", ["min", "geometric"])
def test_zero_denominator(evaluate, key, average):
    with pytest.raises(ValueError, match="denominator"):
        evaluate([0] * 5, [0, 1, 0, 1, 0], key, average_method=average)


def test_weighted_v(evaluate):
    args = dict(min_samples=1)
    v = [
        evaluate([0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1], "vmeasure", args, beta=b)[0]
        for b in [1e-300, 1, 2, 1e308]
    ]
    assert v[0] == pytest.approx(1)
    assert v[0] > v[1] > v[2] > v[3] > 0
    assert evaluate([0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1], "nmi", args)[0] == v[1]


def test_share_only_matching_fits_within_one_embedding(monkeypatch):
    y = np.repeat([0.0, 10.0], 5)[:, None]
    labels = np.repeat(["cat", "dog"], 5)
    fits = []
    fit = evm._fit

    def track(emb, method, args):
        fits.append((method, args.copy()))
        return fit(emb, method, args)

    monkeypatch.setattr(evm, "_fit", track)
    specs = [make_spec("c_evm", clustering="dbscan", measure=k) for k in KEYS]
    specs.extend(
        [
            make_spec("c_evm", clustering="dbscan", noise_policy="as_cluster"),
            make_spec("c_evm", clustering="dbscan", clustering_args={"eps": 1.0}),
            make_spec("c_evm"),
            make_spec("c_evm", measure="ami", clustering_args={"random_state": 0}),
            make_spec("ivm"),
        ]
    )
    runner = ZADU(specs, y)
    results = runner.measure_many([y, y + 1], labels=labels)
    assert len(fits) == 6
    assert results[0] == results[1]
    assert fits[2] == ("kmeans", dict(n_clusters=2, random_state=0, n_init="auto"))
    for run in runner.last_run_info["runs"]:
        assert [m["partition"]["fit_reused"] for m in run["metrics"][:-1]] == [
            False,
            True,
            True,
            True,
            True,
            False,
            False,
            True,
        ]
        assert "partition" not in run["metrics"][-1]


def test_resolved_params():
    spec = make_spec("c_evm", clustering="DBSCAN", measure="AMI")
    req = resolve_metric(spec, 7)
    assert req.params == dict(
        clustering="dbscan",
        measure="ami",
        noise_policy="exclude",
        average_method="arithmetic",
        clustering_args=None,
    )
    assert req.supplied == {"measure", "clustering"}


@pytest.mark.parametrize(
    "params,exc",
    [
        (dict(noise_policy="exclude"), ValueError),
        (dict(clustering="dbscan", noise_policy="other"), ValueError),
        (dict(clustering="dbscan", noise_policy=None), TypeError),
        (dict(average_method="arithmetic"), ValueError),
        (dict(measure="ami", average_method="bad"), ValueError),
        (dict(beta=1), ValueError),
        (dict(measure="vmeasure", beta=0), ValueError),
        (dict(measure="vmeasure", beta=True), TypeError),
        (dict(measure="vmeasure", beta=np.inf), ValueError),
        (dict(clustering_args={"beta": 1}), ValueError),
        (dict(clustering_args="invalid"), TypeError),
    ],
)
def test_conditional_options(params, exc):
    y = np.arange(6.0)[:, None]
    with pytest.raises(exc):
        evm.measure(y, [0] * 3 + [1] * 3, **params)
    with pytest.raises(exc):
        ZADU([make_spec("c_evm", **params)], y)
