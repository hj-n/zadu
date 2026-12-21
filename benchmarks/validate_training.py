"""Measure the returned layouts separately from the training objectives."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from . import benchmark_training as bench
else:
    import benchmark_training as bench


def score_pair(runner, start, end, label):
    def score(y):
        return {key: float(v) for key, v in runner.measure(y, label=label)[0].items()}

    return [score(start), score(end)]


def evaluate(data, name, case, steps, lr):
    """Run one CPU trajectory and keep the raw measurements in both directions."""
    import torch

    metric, params, options = bench.settings(case)
    x = data["x"]
    if metric == "gi" and name in ("mnist", "fashion", "coil20"):
        pixels = np.rint(x * 255).astype(np.uint8)
        np.testing.assert_array_equal(pixels / 255.0, x)
        x = pixels
    label = data["labels"] if metric in bench.LABELS else None
    y0 = data["y"].copy()
    spec = make_spec(metric, **params)
    runner = ZADU([spec], x)
    initial = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
    loss = runner.loss(initial, label=label, **options)
    loss.backward()
    start = perf_counter()
    result, h = runner.optimize(
        init=y0, label=label, steps=steps, lr=lr, return_history=True, **options
    )
    elapsed = perf_counter() - start
    selected = int(np.argmin(h["gap_index"])) if metric == "gi" else steps
    np.testing.assert_array_equal(data["y"], y0)
    if result.dtype != np.float64 or result.shape != y0.shape:
        raise ValueError("Unexpected coordinate shape or dtype")
    grad = initial.grad.detach().numpy()
    if not np.isfinite(grad).all() or not np.isfinite(result).all():
        raise ValueError("Nonfinite initial gradient or returned coordinates")
    with torch.no_grad():
        final = runner.loss(torch.from_numpy(result), label=label, **options).item()
    del runner
    # Use a fresh evaluator. The exact score can move in the opposite
    # direction to a soft loss. Always keep both endpoints.
    scores = score_pair(ZADU([spec], x), y0, result, label)
    info = dict(
        params=params,
        options=options,
        selected=selected,
        seconds=elapsed,
        loss=[loss.item(), final],
        scores=scores,
        history=h,
    )
    if metric == "cadi":
        # Matched new draws at both endpoints. These are Monte Carlo
        # estimates and can overlap the training sample by chance.
        check = ZADU([make_spec("cadi", random_seed=314159, n_triplets=25600)], x)
        info["resampled"] = score_pair(check, y0, result, label)
    check_history(info, len(y0), len(np.unique(data["labels"])), steps)
    return info, dict(gradient=grad, final=result)


def check_history(info, n, classes, steps):
    """Check all recorded steps without treating a soft score as a hard one."""
    h = info["history"]
    if any(
        len(values) != steps + 1 or not np.isfinite(values).all()
        for values in h.values()
    ):
        raise ValueError("Invalid history")
    loss = np.asarray(h["loss"])
    selected = info["selected"]
    expected = int(np.argmin(h["gap_index"])) if "gap_index" in h else steps
    if selected != expected:
        raise ValueError("Incorrect returned step")
    np.testing.assert_allclose(info["loss"], loss[[0, selected]], rtol=1e-8, atol=1e-11)
    first, last = info["scores"]
    if first.keys() != last.keys() or not first:
        raise ValueError("Inconsistent measure() keys")
    for key in first:
        observed = [first[key], last[key]]
        if not np.isfinite(observed).all():
            raise ValueError("Nonfinite measure() value")
        if key in h:
            np.testing.assert_allclose(
                observed, np.asarray(h[key])[[0, selected]], rtol=1e-8, atol=1e-11
            )
        elif "soft_" + key not in h:
            raise ValueError(f"No training score for {key}")
    if info["options"].get("objective") == "soft":
        # Soft GI records a separate exact gap_index at each trial.
        return
    scores = {key: np.asarray(v) for key, v in h.items() if key != "loss"}
    key = next(iter(scores))
    s = scores[key]
    if len(scores) == 2:
        # All directional cases in this suite use the mean objective.
        implied = 1.0 - np.mean(list(scores.values()), axis=0)
    elif key in (
        "stress",
        "scale_normalized_stress",
        "non_metric_stress",
        "topographic_product",
        "soft_neighbor_dissimilarity",
    ):
        implied = s * s
    elif key == "soft_lcmc":
        implied = 1.0 - info["params"]["k"] / (n - 1) - s
    elif key == "calinski_harabasz":
        c = (n - classes) / (classes - 1)
        implied = c / (c + s)
    elif key in (
        "pearson_r",
        "soft_spearman_rho",
        "silhouette",
        "soft_distance_consistency",
        "soft_neighborhood_hit",
    ):
        implied = 1.0 - s
    else:
        implied = s
    np.testing.assert_allclose(loss, implied, rtol=1e-8, atol=1e-11)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--datasets", nargs="+", choices=bench.REAL, default=list(bench.REAL)
    )
    parser.add_argument(
        "--cases", nargs="+", choices=bench.CASES, default=list(bench.CASES)
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    env = bench.environment("cpu")
    failed = []
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            data, meta = bench.read_input(args.inputs, name)
            folder = args.output / name
            folder.mkdir(parents=True, exist_ok=True)
            for case in args.cases:
                path = folder / f"{case}.json"
                arrays = folder / f"{case}.npz"
                record = dict(
                    input=meta, case=case, steps=args.steps, lr=args.lr, env=env
                )
                if path.exists():
                    old = json.loads(path.read_text())
                    if any(old[key] != value for key, value in record.items()):
                        raise ValueError(f"Incompatible run in {path}")
                    if old["status"] == "ok" and arrays.is_file():
                        if (old["params"], old["options"]) != bench.settings(case)[1:]:
                            raise ValueError(f"Case changed for {path}")
                        check_history(old, len(data["x"]), meta["classes"], args.steps)
                        with np.load(arrays, allow_pickle=False) as saved:
                            for key in ("final", "gradient"):
                                value = saved[key]
                                if (
                                    value.shape != data["y"].shape
                                    or not np.isfinite(value).all()
                                ):
                                    raise ValueError(f"Invalid {key} for {path}")
                        continue
                try:
                    info, values = evaluate(data, name, case, args.steps, args.lr)
                    serialized = json.dumps(
                        dict(record, **info, status="ok"), allow_nan=False
                    )
                    np.savez(arrays, **values)
                    print(
                        name, case, round(info["seconds"], 3), info["loss"], flush=True
                    )
                except Exception as exc:
                    serialized = json.dumps(
                        dict(record, status="error", error=repr(exc))
                    )
                    failed.append((name, case))
                    print(name, case, repr(exc), flush=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(serialized)
                tmp.replace(path)
    if failed:
        raise SystemExit(f"Failed cases: {failed}")


if __name__ == "__main__":
    main()
