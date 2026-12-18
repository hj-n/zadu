"""Reproduce the 0.6.0 candidate comparison from two archived src trees."""

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

METRICS = [
    "tnc",
    "mrre",
    "lcmc",
    "nh",
    "ca_tnc",
    "l_tnc",
    "nd",
    "dtm",
    "kl_div",
    "dsc",
    "pr",
    "srho",
    "ivm",
    "c_evm",
    "snc",
    "topo",
    "proc",
    "stress",
    "sn_stress",
    "nm_stress",
    "cadi",
    "gi",
]
SUITES = {
    "neighbors": ["tnc", "ca_tnc", "mrre", "lcmc", "nh", "nd"],
    "pairs": ["pr", "stress", "sn_stress"],
    "ordered": ["srho", "nm_stress"],
    "mixed": ["tnc", "mrre", "lcmc", "nh", "pr", "stress", "sn_stress"],
    "classes": ["dsc", "l_tnc", "c_evm"],
    "all": METRICS,
}
SEEDS = {"snc": {"random_state": 42}, "cadi": {"random_seed": 42}}
EARLIER = {
    "tnc": {"tie_method": "index"},
    "ca_tnc": {"tie_method": "index"},
    "mrre": {"normalization": "paper"},
    "nd": {"graph_mode": "undirected"},
    "dsc": {"tie_method": "first_label"},
    "l_tnc": {"tie_method": "first_label"},
    "snc": {"mode": "legacy"},
    "cadi": {"sampling": "legacy"},
    "gi": {"denominator_floor": 1e-6},
}


def cases():
    for n in (100, 1000, 3000):
        for name in [*METRICS, "neighbors", "pairs", "ordered", "mixed", "all"]:
            yield "numpy", n, name, "single"
    for n in (1000, 3000):
        for mode in ("loop", "batch"):
            yield "numpy", n, "mixed", mode
    for n in (10000, 100000):
        for name in ("dsc", "l_tnc", "c_evm", "cadi", "classes"):
            yield "numpy", n, name, "single"
    yield "numpy", 10000, "nh", "single"
    for n in (1000, 3000):
        for name in ("neighbors", "pairs", "ordered", "mixed", "nh"):
            yield "mlx", n, name, "single"
        for mode in ("loop", "batch"):
            yield "mlx", n, "mixed", mode
    yield "mlx", 10000, "nh", "single"

    for backend in ("numpy", "mlx"):
        for name in ("neighbors", "pairs", "ordered", "mixed"):
            yield backend, 1797, name, "single"
        yield backend, 10000, "pairs", "single"


def data(n):
    import numpy as np

    if n == 1797:
        from sklearn.datasets import load_digits
        from sklearn.decomposition import PCA

        x, labels = load_digits(return_X_y=True)
        return x, [PCA(2, svd_solver="full").fit_transform(x)], labels
    rng = np.random.default_rng(42)
    labels = rng.permutation(n) % 5
    x = rng.normal(size=(n, 16)) + rng.normal(size=(5, 16))[labels]
    ys = [x @ rng.normal(size=(16, 2)) / 4 for _ in range(3)]
    return x, ys, labels


def worker(backend, n, name, mode, profile):
    import numpy as np

    import zadu
    from zadu import ZADU, ExecutionConfig, make_spec

    if Path(zadu.__file__).resolve().parents[1] != Path(
        os.environ["PYTHONPATH"].split(os.pathsep)[0]
    ):
        raise RuntimeError("Unexpected ZADU import")
    gpu = backend == "mlx"
    if gpu:
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal unavailable")
    config = ExecutionConfig(
        backend=backend,
        device="gpu" if gpu else "cpu",
        dtype="float32" if gpu else "float64",
        embedding_workers=2 if mode == "batch" else 1,
    )
    specs = [
        make_spec(
            key,
            **SEEDS.get(key, {}),
            **(EARLIER.get(key, {}) if profile == "earlier" else {}),
        )
        for key in SUITES.get(name, [name])
    ]
    x, ys, labels = data(n)
    inputs = hashlib.sha256()
    for a in [x, *ys, labels]:
        inputs.update(a.tobytes())
    repeats = 7 if n == 100 else 5 if n == 1000 else 3
    if gpu:
        mx.synchronize()
        mx.reset_peak_memory()
    samples = []
    for trial in range(1 + repeats):
        start = time.perf_counter_ns()
        runner = ZADU(specs, x, execution=config)
        if mode == "batch":
            scores = runner.measure_many(ys, labels=labels)
        elif mode == "loop":
            scores = [runner.measure(y, label=labels) for y in ys]
        else:
            scores = [runner.measure(ys[0], label=labels)]
        if gpu:
            mx.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        info = runner.last_run_info
        del runner
        if not trial:
            first = scores
        else:
            for a, b in zip(first, scores, strict=True):
                for left, right in zip(a, b, strict=True):
                    assert left.keys() == right.keys()
                    np.testing.assert_allclose(
                        list(left.values()), list(right.values()), rtol=0, atol=1e-12
                    )
    info_runs = info.get("runs", [info])
    providers = sorted(
        {r["provider"] + "/" + r["kind"] for row in info_runs for r in row["resources"]}
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        input_sha256=inputs.hexdigest(),
        specs=specs,
        first_ms=samples[0],
        times_ms=samples[1:],
        median_ms=median(samples[1:]),
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        metal_peak_bytes=mx.get_peak_memory() if gpu else None,
        providers=providers,
        native_batch=info.get("provider_batching", False),
        scores=first,
    )


def schedule(selected):
    for i, (backend, n, name, mode) in enumerate(cases()):
        if selected not in ("both", backend):
            continue
        profiles = ["base", "candidate"]
        if any(m in EARLIER for m in SUITES.get(name, [name])) and name != "all":
            profiles.append("earlier")
        for profile in (profiles if i % 2 == 0 else reversed(profiles)):
            yield backend, n, name, mode, profile


def difference(left, right):
    if left["input_sha256"] != right["input_sha256"]:
        raise ValueError("Inputs differ")
    errors = []
    for a, b in zip(left["scores"], right["scores"], strict=True):
        for x, y in zip(a, b, strict=True):
            if x.keys() != y.keys():
                raise ValueError("Output keys differ")
            errors.extend(abs(x[key] - y[key]) for key in x)
    return max(errors)


def export(out, selected):
    """Keep speed ratios separate from changes in scoring conventions."""
    records = {}
    for key in schedule(selected):
        row = json.loads((out / ("-".join(map(str, key)) + ".json")).read_text())
        if row["median_ms"] != median(row["times_ms"]) or row["median_ms"] <= 0:
            raise ValueError(f"Invalid timings for {key}")
        records[key] = row
    rows = []
    for (backend, n, name, mode, profile), row in records.items():
        key = backend, n, name, mode
        baseline = records[(*key, "base")]
        if mode == "batch":
            loop = records[backend, n, name, "loop", profile]
            if difference(row, loop) > 1e-10:
                raise ValueError(f"Loop and batch scores differ for {key} {profile}")
        compare = (
            profile != "base"
            and name not in ("all", "proc")
            and (profile == "earlier" or (*key, "earlier") not in records)
            and (
                backend != "mlx"
                or all(
                    any(item.startswith("mlx/") for item in run["providers"])
                    for run in (baseline, row)
                )
            )
            and difference(row, baseline) <= 1e-10
        )
        rows.append(
            dict(
                backend=backend,
                n=n,
                workload=name,
                mode=mode,
                profile=profile,
                median_ms=row["median_ms"],
                first_ms=row["first_ms"],
                speedup_vs_base=(
                    round(baseline["median_ms"] / row["median_ms"], 5)
                    if compare
                    else ""
                ),
                peak_rss_bytes=row["peak_rss_bytes"],
                metal_peak_bytes=row["metal_peak_bytes"],
                native_batch=row["native_batch"],
                providers=" ".join(row["providers"]),
                times_ms=" ".join(map(str, row["times_ms"])),
                input_sha256=row["input_sha256"],
            )
        )
    with (out / f"timings-{selected}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    targets = {
        "base": args.base.resolve() / "src",
        "candidate": args.candidate.resolve() / "src",
    }
    for src in targets.values():
        if not (src / "zadu/__init__.py").is_file():
            raise ValueError(f"No source tree at {src}")
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[key] = "1"
    packages = ["numpy", "scipy", "scikit-learn", "numba", "hdbscan", "threadpoolctl"]
    if args.backend != "numpy":
        packages.append("mlx")
    meta = dict(
        python=platform.python_version(),
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        packages={p: version(p) for p in packages},
    )
    manifest = args.out / f"environment-{args.backend}.json"
    if manifest.exists():
        if not args.resume:
            raise FileExistsError(manifest)
        if json.loads(manifest.read_text()) != meta:
            raise ValueError("Environment changed since the previous run")
    else:
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    jobs = list(schedule(args.backend))
    for j, key in enumerate(jobs, 1):
        output = args.out / ("-".join(map(str, key)) + ".json")
        if output.exists():
            if args.resume:
                continue
            raise FileExistsError(output)
        src = targets["base" if key[-1] == "base" else "candidate"]
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(src), os.environ.get("PYTHONPATH")))
        )
        result = subprocess.run(
            [sys.executable, __file__, "--worker", json.dumps(key)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        row = json.loads(result.stdout)
        output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        print(
            j,
            len(jobs),
            round(time.monotonic() - start, 1),
            *key,
            round(row["median_ms"], 3),
            flush=True,
        )

    export(args.out, args.backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--backend", choices=["both", "numpy", "mlx"], default="both")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse finished cases only for the same sources and environment",
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker:
        print(json.dumps(worker(*json.loads(options.worker)), allow_nan=False))
    elif not all((options.out, options.base, options.candidate)):
        parser.error("--base, --candidate and --out are required")
    else:
        try:
            run(options)
        except subprocess.CalledProcessError as e:
            print(e.stderr, file=sys.stderr)
            raise
