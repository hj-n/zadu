"""Refine PCA with Gaussian SNE and rescore saved layouts under both KL models."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

KEY = "kl_divergence"
STEPS = 1000
PERPLEXITY = 30
CONTROLS = ("pca", "stress", "sn", "pr", "tsne", "sklearn")


def run(name, raw, baseline, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, raw, False)
    arrays = dict(rows=rows, labels=labels)
    prior = json.loads((baseline / f"{name}.json").read_text())
    assert prior["perplexity"] == PERPLEXITY and prior["steps"] == STEPS
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        for stage in CONTROLS:
            arrays[stage] = saved["zadu" if stage == "tsne" else stage]
        arrays["tsne_history"] = saved["history"]
    initial = arrays["pca"]
    spec = make_spec("kl_div", method="sne", perplexity=PERPLEXITY)
    start = perf_counter()
    runner = ZADU([spec], x)
    prepare = perf_counter() - start
    start = perf_counter()
    final, history = runner.optimize(
        init=initial, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    arrays["sne"] = final
    curve = arrays["history"] = np.asarray(history[KEY])
    assert np.isfinite(curve).all() and len(curve) == STEPS + 1
    np.testing.assert_array_equal(curve, history["loss"])
    print(name, "Adam", curve[[0, 200, -1]], f"{seconds:.2f}s", flush=True)
    result = dict(
        name=name,
        shape=list(x.shape),
        steps=STEPS,
        perplexity=PERPLEXITY,
        torch_version=torch.__version__,
        prepare_seconds=prepare,
    )

    evaluator = ZADU(
        [
            spec,
            make_spec("kl_div", method="tsne", perplexity=PERPLEXITY),
            make_spec("tnc", k=10),
            make_spec("pr"),
            make_spec("stress"),
            make_spec("sn_stress"),
        ],
        x,
    )
    for stage in (*CONTROLS, "sne"):
        sne, tsne, *others = evaluator.measure(arrays[stage])
        scores = result[stage] = dict(
            sne_kl=sne[KEY], sne_per_row=sne[KEY] / len(x), tsne_kl=tsne[KEY]
        )
        for row in others:
            scores.update(row)
        assert np.isfinite(list(scores.values())).all()
        if stage != "sne":
            saved = prior["zadu" if stage == "tsne" else stage]
            np.testing.assert_allclose(tsne[KEY], saved[KEY], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        curve[[0, -1]],
        [result["pca"]["sne_kl"], result["sne"]["sne_kl"]],
        rtol=1e-12,
        atol=1e-12,
    )
    result["sne"].update(
        lr=0.1,
        seconds=seconds,
        best_step=int(curve.argmin()),
        step200=float(curve[200]),
        rms_movement=float(np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))),
    )
    result.update(profile(runner, initial))
    np.savez_compressed(output / f"{name}.npz", **arrays)
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        name,
        "SNE per row",
        result["pca"]["sne_per_row"],
        "->",
        result["sne"]["sne_per_row"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", required=True, type=Path, help="Stress benchmark raw cache"
    )
    parser.add_argument(
        "--baseline", required=True, type=Path, help="t-SNE benchmark output"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.raw.resolve().parent):
        parser.error("Use a separate output directory to preserve the baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.raw, args.baseline, args.output)


if __name__ == "__main__":
    main()
