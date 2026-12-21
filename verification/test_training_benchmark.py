"""Small offline checks for the 0.6.1 training benchmark protocol."""

import json

import numpy as np
import pytest

from benchmarks import benchmark_training as bench
from benchmarks import compare_training as compare
from benchmarks import training_inputs as inputs
from zadu import ZADU


def test_training_coverage():
    assert set(bench.PRIMARY) == set(ZADU.ABBREVIATIONS) - {"c_evm", "snc"}
    assert len(set(inputs.REAL)) == 10
    assert len(inputs.SYNTHETIC) == 5
    assert len(bench.CASES) == 28
    assert set(name.split(".")[0] for name in bench.EXTRA) <= bench.PRIMARY.keys()
    assert bench.settings("gi.soft") == (
        "gi",
        {},
        dict(objective="soft", temperature=0.1),
    )


def test_freeze_and_corruption(tmp_path):
    raw = tmp_path / "raw"
    frozen = tmp_path / "inputs"
    inputs.freeze(raw, frozen, ["iris", "wine", "cancer"])
    a, meta = bench.read_input(frozen, "iris")
    assert meta["shape"] == [149, 4]
    assert len(np.unique(a["rows"])) == 149
    wine, _ = bench.read_input(frozen, "wine")
    np.testing.assert_allclose(wine["x"].mean(axis=0), 0, atol=1e-12)
    inputs.freeze(raw, frozen, ["iris"])
    a["y"][0, 0] += 1
    np.savez(frozen / "iris.npz", **a)
    with pytest.raises(ValueError, match="mismatch"):
        bench.read_input(frozen, "iris")
    with pytest.raises(ValueError, match="overwrite"):
        inputs.freeze(raw, frozen, ["iris"])


def test_fixed_prefix_and_cache_digest(tmp_path):
    a = inputs.arrays("synthetic-500", tmp_path)
    b = inputs.arrays("synthetic-1000", tmp_path)
    for k in ["x", "rows", "labels"]:
        np.testing.assert_array_equal(a[k], b[k][:500])
    (tmp_path / "seeds.zip").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        inputs.arrays("seeds", tmp_path)


def test_paired_results(tmp_path):
    a, b = [tmp_path / p / "cpu4-f64" for p in ("old", "new")]

    def write(root, ms, grad, identifier="pinned"):
        directory = root / "iris"
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(
            input=dict(name="iris", shape=[3, 4], sha256=identifier),
            case="stress",
            profile=root.name,
            metric="stress",
            params={},
            options={},
            resolved={},
            input_dtype="float64",
            steps=1,
            repeats=3,
            lr=0.01,
            pair_ms=ms,
            status="ok",
            loss=0.0,
        )
        (directory / "stress.json").write_text(json.dumps(record))
        np.savez(
            directory / "stress.npz",
            gradient=np.full((3, 2), grad),
            final=np.zeros((3, 2)),
        )

    def pair():
        return compare.compare_cell(a, b, "iris", "stress", rtol=1e-8, atol=1e-11)

    write(a, 30, 0.0)
    missing = pair()
    assert missing["status"] == "missing"
    write(b, 1, 0.0)
    ok = pair()
    assert compare.summary([ok])["validated_geomean"] == pytest.approx(30.0)
    assert compare.summary([ok, missing])["validated_geomean"] is None
    write(b, 1, 1e-4)
    assert pair()["status"] == "drift"
    assert compare.summary([pair()])["validated_geomean"] is None
    write(b, 1, 0.0, "changed")
    with pytest.raises(ValueError, match="Mismatched input"):
        pair()


def test_training_run(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("psutil")
    from argparse import Namespace

    inputs.freeze(tmp_path / "raw", tmp_path / "frozen", ["iris"])
    args = Namespace(
        inputs=tmp_path / "frozen",
        output=tmp_path / "output",
        datasets=["iris"],
        cases=["stress", "nh", "gi.soft"],
        repeats=2,
        steps=1,
        profile="cpu1-f64",
    )
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            bench.run(args)
            bench.run(args)
            for case in args.cases:
                prefix = args.output / args.profile / "iris"
                result = json.loads((prefix / f"{case}.json").read_text())
                assert result["status"] == "ok"
                assert result["pair_ms"] > 0 and result["train_ms"] > 0
                assert len(result["samples_ms"]) == 2
                with np.load(prefix / f"{case}.npz") as data:
                    assert data["gradient"].shape == data["final"].shape == (149, 2)
                    assert np.isfinite(data["gradient"]).all()
            args.steps = 2
            with pytest.raises(ValueError, match="Configuration changed"):
                bench.run(args)
    finally:
        torch.set_num_threads(threads)


def test_goals():
    compare.validate_goal("cpu", "cpu4-f64", "cpu4-f64")
    compare.validate_goal("gpu", "cpu4-f32", "mps-f32")
    compare.validate_goal("gpu", "cpu4-f64", "cuda-f64")
    for args in [
        ("cpu", "cpu1-f64", "cpu4-f64"),
        ("gpu", "cpu4-f32", "cpu4-f32"),
        ("gpu", "cpu4-f64", "mps-f32"),
    ]:
        with pytest.raises(ValueError):
            compare.validate_goal(*args)
    ratio = [dict(status="ok", speedup=15)]
    assert compare.summary(ratio, "cpu")["target_met"] is False
    assert compare.summary(ratio, "gpu")["target_met"] is True
    assert (
        compare.summary([*ratio, dict(status="missing")], "gpu")["target_met"] is None
    )
