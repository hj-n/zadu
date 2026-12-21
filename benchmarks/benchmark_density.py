"""Refine PCA with TopoAE density KL or L1 and compare density and neighborhood scores."""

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

KL = "kl_divergence"
DTM = "distance_to_measure"
STEPS = 1000
SIGMA = 0.1
CONTROLS = ("pca", "stress", "sn", "pr", "tsne", "sklearn", "sne")


def run(name, raw, baseline, output, objective="density"):
    controls = CONTROLS if objective == "density" else (*CONTROLS, "density")
    key = KL if objective == "density" else DTM
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, raw, False)
    arrays = dict(rows=rows, labels=labels)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        for stage in controls:
            arrays[stage] = saved[stage]
        if objective == "topoae":
            arrays["density_history"] = saved["history"]
    initial = arrays["pca"]
    kl = make_spec("kl_div", method="density", sigma=SIGMA)
    dtm = make_spec("dtm", method="topoae", sigma=SIGMA)
    spec = kl if objective == "density" else dtm
    start = perf_counter()
    runner = ZADU([spec], x)
    prepare = perf_counter() - start
    start = perf_counter()
    final, history = runner.optimize(
        init=initial, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    arrays[objective] = final
    curve = arrays["history"] = np.asarray(history[key])
    assert np.isfinite(curve).all() and len(curve) == STEPS + 1
    np.testing.assert_array_equal(curve, history["loss"])
    print(name, "Adam", curve[[0, 200, -1]], f"{seconds:.2f}s", flush=True)
    result = dict(
        name=name,
        objective=objective,
        shape=list(x.shape),
        steps=STEPS,
        sigma=SIGMA,
        torch_version=torch.__version__,
        prepare_seconds=prepare,
    )

    evaluator = ZADU(
        [
            kl,
            dtm,
            make_spec("tnc", k=10),
            make_spec("pr"),
            make_spec("stress"),
            make_spec("sn_stress"),
        ],
        x,
    )
    for stage in (*controls, objective):
        scores = evaluator.measure(arrays[stage])
        result[stage] = {k: v for row in scores for k, v in row.items()}
        assert np.isfinite(list(result[stage].values())).all()
        assert result[stage][DTM] ** 2 <= 2 * result[stage][KL] + 1e-14
    densities = [
        r for r in evaluator.last_run_info["resources"] if r["kind"] == "density"
    ]
    assert len(densities) == 2 and all(r["consumer_count"] == 2 for r in densities)
    np.testing.assert_allclose(
        curve[[0, -1]], [result["pca"][key], result[objective][key]], atol=1e-12, rtol=0
    )
    result[objective].update(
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
        "T/C",
        result[objective]["trustworthiness"],
        result[objective]["continuity"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", required=True, type=Path, help="Stress benchmark raw cache"
    )
    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
        help="SNE output for density KL, density KL output for TopoAE L1",
    )
    parser.add_argument("--objective", choices=("density", "topoae"), default="density")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.raw.resolve().parent):
        parser.error("Use a separate output directory to preserve the baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.raw, args.baseline, args.output, args.objective)


if __name__ == "__main__":
    main()
