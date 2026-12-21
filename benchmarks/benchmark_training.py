"""Reproducible full-batch differentiable loss benchmarks. See benchmarks/README.md."""

import argparse
import gc
import json
import os
import platform
import subprocess
import threading
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from .training_inputs import REAL, SYNTHETIC, fingerprint, freeze
else:
    from training_inputs import REAL, SYNTHETIC, fingerprint, freeze

# Each primary case contributes once to the metric-balanced target.
PRIMARY = {
    "stress": {},
    "sn_stress": {},
    "pr": {},
    "srho": {},
    "nm_stress": {},
    "kl_div": dict(method="tsne", scale="none", perplexity=30),
    "dtm": dict(method="topoae", sigma=0.1),
    "proc": dict(k=10),
    "topo": dict(k=10),
    "tnc": dict(k=10),
    "ca_tnc": dict(k=10),
    "mrre": dict(k=10),
    "lcmc": dict(k=10),
    "nh": dict(k=10),
    "nd": dict(k=10, graph_mode="undirected"),
    "ivm": dict(measure="silhouette"),
    "dsc": {},
    "cadi": dict(random_seed=42),
    "l_tnc": dict(cvm="dsc"),
    "gi": {},
}
EXTRA = {
    "kl_div.sne": dict(method="sne", perplexity=30),
    "kl_div.density": dict(method="density", sigma=0.1),
    "dtm.chazal": dict(method="chazal", mass=0.1),
    "ivm.ch": dict(measure="calinski_harabasz"),
    "ivm.db": dict(measure="davies_bouldin"),
    "nd.directed": dict(k=10, graph_mode="directed"),
    "l_tnc.ch_a": dict(cvm="ch_a"),
    "gi.soft": {},
}
CASES = {**PRIMARY, **EXTRA}
LABELS = {"ivm", "nh", "cadi", "dsc", "l_tnc", "ca_tnc"}
PROFILES = {
    "cpu1-f64": ("cpu", 1, "float64"),
    "cpu4-f64": ("cpu", 4, "float64"),
    "cpu1-f32": ("cpu", 1, "float32"),
    "cpu4-f32": ("cpu", 4, "float32"),
    "mps-f32": ("mps", 4, "float32"),
    "cuda-f32": ("cuda", 4, "float32"),
    "cuda-f64": ("cuda", 4, "float64"),
}


def read_input(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
        data = dict(archive)
    meta = json.loads((directory / f"{name}.json").read_text())
    if meta["name"] != name or fingerprint(data) != meta["sha256"]:
        raise ValueError(f"Frozen input mismatch for {name}")
    return data, meta


def settings(case):
    opts = dict(objective="soft", temperature=0.1) if case == "gi.soft" else {}
    return case.split(".")[0], CASES[case], opts


def git_info():
    def git(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty_src": bool(git("status", "--porcelain", "--", "src")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_src": None}


def environment(device):
    import numba
    import scipy
    import sklearn
    import torch

    return dict(
        **git_info(),
        python=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        numba=numba.__version__,
        cuda=torch.version.cuda,
        accelerator=torch.cuda.get_device_name() if device == "cuda" else device,
        mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
    )


class Memory:
    """Sample process RSS and live MPS tensor bytes during untimed warmup."""

    def __init__(self, device):
        import psutil
        import torch

        self.proc = psutil.Process()
        self.device = device
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.start = self.peak = self.proc.memory_info().rss
        self.gpu = None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def poll(self):
        import torch

        self.peak = max(self.peak, self.proc.memory_info().rss)
        if self.device == "mps":
            self.gpu = max(self.gpu or 0, torch.mps.current_allocated_memory())

    def sample(self):
        while not self.stop.wait(0.005):
            self.poll()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        import torch

        self.stop.set()
        self.thread.join()
        self.poll()
        if self.device == "cuda":
            self.gpu = torch.cuda.max_memory_allocated()


def benchmark(data, meta, case, profile, repeats, steps):
    import torch

    from zadu import ZADU, make_spec

    device, _, dtype = PROFILES[profile]
    sync = {
        "cpu": lambda: None,
        "cuda": torch.cuda.synchronize,
        "mps": torch.mps.synchronize,
    }[device]
    metric, params, options = settings(case)
    x = data["x"]
    if metric == "gi" and meta["name"] in ("mnist", "fashion", "coil20"):
        # Same exact pixel units as benchmark_gi.py.
        pixels = np.rint(x * 255).astype(np.uint8)
        np.testing.assert_array_equal(pixels / 255.0, x)
        x = pixels
    if metric in LABELS:
        options["label"] = data["labels"]
    y = torch.tensor(
        data["y"], device=device, dtype=getattr(torch, dtype), requires_grad=True
    )
    sync()
    with Memory(device) as mem:
        t = perf_counter()
        runner = ZADU([make_spec(metric, **params)], x)
        sync()
        setup = perf_counter() - t
        loss = runner.loss(y, **options)
        loss.backward()
        sync()
        first = perf_counter() - t - setup
        mem.poll()
    grad = y.grad.detach().cpu().double().numpy().copy()
    value = loss.item()
    if not np.isfinite(value) or not np.isfinite(grad).all():
        raise FloatingPointError("Nonfinite initial value or gradient")
    del loss
    # Fixed inputs across repeats. Some CPU objectives calculate the gradient
    # inside forward, so compare paired wall times, never backward alone.
    samples = []
    for _ in range(repeats):
        y.grad = None
        sync()
        a = perf_counter()
        loss = runner.loss(y, **options)
        sync()
        b = perf_counter()
        loss.backward()
        sync()
        c = perf_counter()
        samples.append([(b - a) * 1000, (c - b) * 1000])
        del loss
    lr = 0.03 * float(data["y"].std())
    elapsed = None
    if steps:
        # Keep identical optimizer semantics on CPU and accelerator. The
        # public optimize() always selects CPU float64 and may pick a best GI.
        adam = torch.optim.Adam([y], lr=lr, foreach=False)
        sync()
        t = perf_counter()
        for _ in range(steps):
            adam.zero_grad(set_to_none=True)
            loss = runner.loss(y, **options)
            loss.backward()
            adam.step()
        sync()
        elapsed = 1000 * (perf_counter() - t)
        if not torch.isfinite(y).all() or not torch.isfinite(y.grad).all():
            raise FloatingPointError("Nonfinite Adam state")
    info = dict(
        setup_ms=setup * 1000,
        first_ms=first * 1000,
        forward_ms=median(p[0] for p in samples),
        backward_ms=median(p[1] for p in samples),
        pair_ms=median(sum(p) for p in samples),
        samples_ms=samples,
        train_ms=elapsed,
        lr=lr,
        loss=value,
        grad_norm=float(np.linalg.norm(grad)),
        rss_start=mem.start,
        rss_peak=mem.peak,
        device_peak=mem.gpu,
        resolved=dict(runner._metrics[0].params),
        input_dtype=str(x.dtype),
    )
    return info, dict(gradient=grad, final=y.detach().cpu().double().numpy())


def run(args):
    import torch

    device, threads, _ = PROFILES[args.profile]
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    env = environment(device)
    failures = []
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            data, meta = read_input(args.inputs, name)
            folder = args.output / args.profile / name
            folder.mkdir(parents=True, exist_ok=True)
            for case in args.cases:
                path = folder / f"{case}.json"
                arrays = folder / f"{case}.npz"
                record = dict(
                    input=meta,
                    case=case,
                    profile=args.profile,
                    metric=settings(case)[0],
                    params=settings(case)[1],
                    options=settings(case)[2],
                    repeats=args.repeats,
                    steps=args.steps,
                    env=env,
                )
                if path.exists():
                    old = json.loads(path.read_text())
                    if any(old[k] != v for k, v in record.items()):
                        raise ValueError(
                            f"Configuration changed for {path}. Use a fresh output."
                        )
                    if old["status"] == "ok" and arrays.exists():
                        continue
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()
                if device == "cuda":
                    torch.cuda.empty_cache()
                try:
                    info, values = benchmark(
                        data, meta, case, args.profile, args.repeats, args.steps
                    )
                    np.savez(arrays, **values)
                    record.update(status="ok", **info)
                except (
                    ValueError,
                    TypeError,
                    RuntimeError,
                    ArithmeticError,
                    MemoryError,
                ) as err:
                    record.update(status="error", error=f"{type(err).__name__}: {err}")
                    failures.append(str(path))
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                temp.replace(path)
                print(
                    args.profile,
                    name,
                    case,
                    record.get("error", round(record.get("pair_ms", 0), 3)),
                    flush=True,
                )
            del data
    if failures:
        raise SystemExit(f"{len(failures)} failed cases, see JSON results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("raw", type=Path)
    prep.add_argument("--download", action="store_true")
    bench = commands.add_parser("run")
    for cmd in (prep, bench):
        cmd.add_argument("inputs", type=Path)
        cmd.add_argument(
            "--datasets", nargs="+", choices=REAL + SYNTHETIC, default=REAL
        )
    bench.add_argument("output", type=Path)
    bench.add_argument("--profile", choices=PROFILES, required=True)
    bench.add_argument("--cases", nargs="+", choices=CASES, default=list(PRIMARY))
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.raw, args.inputs, args.datasets, args.download)
    else:
        if args.repeats < 1 or args.steps < 0:
            parser.error("Use positive repeats and nonnegative steps")
        run(args)


if __name__ == "__main__":
    main()
