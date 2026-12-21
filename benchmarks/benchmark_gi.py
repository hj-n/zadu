"""Compare fixed-face and relaxed Gap Index training on matched starts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_tnc import DATASETS, STEPS, TEMPERATURES, K, inputs, peak_mib
else:
    from benchmark_tnc import DATASETS, STEPS, TEMPERATURES, K, inputs, peak_mib


def run(name, baseline, output):
    x, labels, rows, pca = inputs(name, baseline)
    if name == "iris":
        first = np.sort(np.unique(x, axis=0, return_index=True)[1])
        x, labels, rows, pca = (a[first] for a in (x, labels, rows, pca))
    # Work in raw pixel units for exact integer Gram determinants. Keep the
    # original baseline input for tie-sensitive neighborhood evaluations.
    raw = x
    if name in {"mnist", "fashion", "coil20"}:
        raw = np.rint(x * 255).astype(np.uint8)
        np.testing.assert_array_equal(raw / 255.0, x)
    starts = {
        "pca": pca,
        "random": np.random.default_rng(42).standard_normal(pca.shape),
    }
    np.savez_compressed(
        output / f"{name}.npz", x=raw, labels=labels, rows=rows, **starts
    )
    runner = ZADU([make_spec("gi")], raw)
    evaluator = ZADU(
        [
            make_spec("tnc", k=K, tie_method="expected"),
            make_spec("lcmc", k=K, tie_method="index"),
        ],
        x,
    )

    def evaluate(y):
        results = runner.measure(y) + evaluator.measure(y)
        return {key: value for scores in results for key, value in scores.items()}

    before = {key: evaluate(y) for key, y in starts.items()}
    for tau in (None, 0.05, *(t for t in TEMPERATURES if t != 0.05)):
        mode = "fixed" if tau is None else "soft"
        for start, y in starts.items():
            tag = f"{name}-{start}-{mode}" + (f"-{tau}" if tau else "")
            options = dict(objective=mode, temperature=tau)
            lr = 0.03 * float(y.std())
            print(tag, "start", flush=True)
            v = torch.tensor(y, dtype=torch.float64, requires_grad=True)
            loss = runner.loss(v, **options)
            loss.backward()
            assert torch.isfinite(v.grad).all()
            begin = perf_counter()
            best, h = runner.optimize(
                init=y, steps=STEPS, lr=lr, return_history=True, **options
            )
            elapsed = perf_counter() - begin
            assert np.isfinite(best).all()
            for values in h.values():
                assert len(values) == STEPS + 1 and np.isfinite(values).all()
            scores = h["gap_index"]
            after = evaluate(best)
            assert scores[0] == before[start]["gap_index"]
            assert min(scores) == after["gap_index"]
            if mode == "fixed":
                np.testing.assert_array_equal(h["loss"], scores)
            np.testing.assert_allclose(loss.item(), h["loss"][0], atol=1e-12)
            record = dict(
                dataset=name,
                n=len(x),
                start=start,
                steps=STEPS,
                lr=lr,
                **options,
                initial=before[start],
                best=after,
                best_step=int(np.argmin(scores)),
                last_gi=scores[-1],
                increases=int(np.sum(np.diff(scores) > 0)),
                grad_norm=v.grad.norm().item(),
                seconds=elapsed,
                process_peak_mib=peak_mib(),
                torch_version=torch.__version__,
                threads=torch.get_num_threads(),
            )
            np.savez_compressed(output / f"{tag}.npz", best=best, **h)
            (output / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(tag, round(elapsed, 3), min(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in (args.dataset,) if args.dataset else DATASETS:
            run(name, args.baseline, args.output)
