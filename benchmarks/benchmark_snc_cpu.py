"""Benchmark exact sparse/batched SNC against dense rank products and scalar sums."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from zadu import ZADU
from zadu.measures.utils.knn import knn
from zadu.measures.utils.snc_cpu import SNCCPU

try:
    import resource
except ImportError:  # pragma: no cover - only exercised on Windows
    resource = None


class _DenseScalarSNCCPU(SNCCPU):
    """Compute dense rank products and scalar block sums for the same draws."""

    def fit(self, record_vis_info=False, knn_info=None):
        self.record = record_vis_info
        self.raw_knn, self.emb_knn = (knn(z, self.k) for z in (self.raw, self.emb))
        self.raw_snn, self.emb_snn = (
            self._dense_weighted_snn(ids) for ids in (self.raw_knn, self.emb_knn)
        )
        self.raw_peak, self.emb_peak = int(self.raw_snn.max()), int(self.emb_snn.max())
        self.raw_knn_similarity = (
            np.take_along_axis(self.raw_snn, self.raw_knn, axis=1) / self.raw_peak
        )
        self.emb_knn_similarity = (
            np.take_along_axis(self.emb_snn, self.emb_knn, axis=1) / self.emb_peak
        )
        self.scales = (1.0, 1.0)

    def _dense_weighted_snn(self, indices):
        from scipy.sparse import csr_matrix

        rows = np.repeat(np.arange(self.n), self.k)
        weights = np.tile(np.arange(self.k, 0, -1), self.n)
        graph = csr_matrix((weights, (rows, indices.ravel())), shape=(self.n, self.n))
        product = (graph @ graph.T).toarray()
        np.fill_diagonal(product, 0)
        return product

    @staticmethod
    def _sample_similarity(graph, ids):
        return graph[np.ix_(ids, ids)]

    @staticmethod
    def _cluster_sums(graph, ids, starts):
        groups = np.split(ids, starts[1:])
        return np.array([[graph[np.ix_(a, b)].sum() for b in groups] for a in groups])


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--dimension", type=int, default=20)
    parser.add_argument("--embedding-dimension", type=int, default=2)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--walk-num-ratio", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--worker",
        choices=("dense", "planned-single", "planned-parallel"),
        help=argparse.SUPPRESS,
    )
    return parser


def _peak_rss_mib():
    if resource is None:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    return peak / (1024**2)


def _median(function, repeat):
    durations = []
    value = None
    for _ in range(repeat):
        gc.collect()
        started = perf_counter()
        value = function()
        durations.append(perf_counter() - started)
    return float(np.median(durations)), value


def _dense_scores(args, orig, emb):
    obj = _DenseScalarSNCCPU(
        orig,
        emb,
        iteration=args.iterations,
        walk_num_ratio=args.walk_num_ratio,
        k=args.neighbors,
        random_state=args.seed,
    )
    obj.fit()
    return {"steadiness": obj.steadiness(), "cohesiveness": obj.cohesiveness()}


def _specs(args, workers):
    return [
        {
            "id": "snc",
            "params": {
                "iteration": args.iterations,
                "walk_num_ratio": args.walk_num_ratio,
                "k": args.neighbors,
                "random_state": args.seed,
                "n_jobs": workers,
            },
        }
    ]


def _worker(args):
    rng = np.random.default_rng(args.seed)
    orig = rng.normal(size=(args.samples, args.dimension))
    emb = orig @ rng.normal(
        size=(args.dimension, args.embedding_dimension)
    ) + 0.05 * rng.normal(size=(args.samples, args.embedding_dimension))

    if args.worker == "dense":
        seconds, score = _median(lambda: _dense_scores(args, orig, emb), args.repeat)
        cache_bytes = 2 * args.samples**2 * 8 + 4 * args.samples * args.neighbors * 8
        planned_peak_bytes = None
        effective_workers = 1
    else:
        workers = 1 if args.worker == "planned-single" else args.workers
        specs = _specs(args, workers)
        runner = ZADU(specs, orig)
        seconds, scores = _median(lambda: runner.measure(emb), args.repeat)
        score = scores[0]
        cache_bytes = runner.estimated_cache_bytes
        planned_peak_bytes = runner.last_run_info["planned_peak_bytes"]
        effective_workers = runner.last_run_info["snc_strategy"]["effective_workers"][0]

    return {
        "mode": args.worker,
        "seconds": seconds,
        "peak_rss_mib": _peak_rss_mib(),
        "estimated_cache_bytes": cache_bytes,
        "planned_peak_bytes": planned_peak_bytes,
        "effective_workers": effective_workers,
        "score": score,
    }


def _run_worker(args, mode):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--samples",
        str(args.samples),
        "--dimension",
        str(args.dimension),
        "--embedding-dimension",
        str(args.embedding_dimension),
        "--neighbors",
        str(args.neighbors),
        "--iterations",
        str(args.iterations),
        "--walk-num-ratio",
        str(args.walk_num_ratio),
        "--workers",
        str(args.workers),
        "--repeat",
        str(args.repeat),
        "--seed",
        str(args.seed),
        "--worker",
        mode,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def _score_delta(left, right):
    return max(abs(left[key] - right[key]) for key in left)


def main():
    args = _parser().parse_args()
    if args.samples < 3 or args.neighbors < 2 or args.neighbors >= args.samples:
        raise ValueError("samples and neighbors are outside the supported range")
    if args.iterations < 1 or args.repeat < 1 or args.workers < 1:
        raise ValueError("iterations, repeat, and workers must be positive")
    if args.worker is not None:
        print(json.dumps(_worker(args)))
        return

    dense = _run_worker(args, "dense")
    planned_single = _run_worker(args, "planned-single")
    planned_parallel = _run_worker(args, "planned-parallel")
    payload = {
        "metadata": {
            "samples": args.samples,
            "dimension": args.dimension,
            "embedding_dimension": args.embedding_dimension,
            "neighbors": args.neighbors,
            "iterations": args.iterations,
            "walk_num_ratio": args.walk_num_ratio,
            "workers": args.workers,
            "repeat": args.repeat,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "dense": dense,
        "planned_single": planned_single,
        "planned_parallel": planned_parallel,
        "single_speedup": dense["seconds"] / planned_single["seconds"],
        "parallel_speedup": dense["seconds"] / planned_parallel["seconds"],
        "parallel_over_single": (
            planned_single["seconds"] / planned_parallel["seconds"]
        ),
        "single_score_delta": _score_delta(dense["score"], planned_single["score"]),
        "parallel_score_delta": _score_delta(
            planned_single["score"], planned_parallel["score"]
        ),
    }
    print(json.dumps(payload, indent=2))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
