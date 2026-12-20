"""Refine a PCA embedding with squared Stress and rescore it independently.

Run from the checkout with an editable installation of zadu[torch].
"""

import json
import platform
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import pdist
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA

from zadu import ZADU


def main():
    torch.set_num_threads(1)
    x, _ = make_swiss_roll(n_samples=256, noise=0.1, random_state=42)
    initial = PCA(n_components=2, svd_solver="full").fit_transform(x)
    y = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([y], lr=0.1)
    runner = ZADU([{"id": "stress"}], x)
    evaluator = ZADU(
        [{"id": "stress"}, {"id": "sn_stress"}, {"id": "tnc", "params": {"k": 10}}],
        x,
    )
    snapshots = {}

    def record(step, points):
        a, b, c = evaluator.measure(points)
        loss = runner.loss(torch.tensor(points)).item()
        np.testing.assert_allclose(loss, a["stress"] ** 2, rtol=1e-12)
        snapshots[step] = {
            "loss": loss,
            **a,
            **b,
            **c,
            "rms_movement": float(
                np.sqrt(np.mean(np.sum((points - initial) ** 2, axis=1)))
            ),
        }

    record("initial", initial)
    # A uniform expansion alone can improve ordinary Stress. Compare to the
    # optimal uniform scale without changing the PCA neighborhood structure.
    u, v = pdist(x), pdist(initial)
    factor = (u @ v) / (v @ v)
    record("scale_only", initial * factor)
    forward, backward = [], []
    for step in range(1, 201):
        optimizer.zero_grad(set_to_none=True)
        start = perf_counter()
        loss = runner.loss(y)
        middle = perf_counter()
        loss.backward()
        end = perf_counter()
        optimizer.step()
        if step > 10:
            forward.append((middle - start) * 1000)
            backward.append((end - middle) * 1000)
        if step in (1, 10, 50, 100, 200):
            record(str(step), y.detach().numpy())
    assert snapshots["200"]["stress"] < snapshots["scale_only"]["stress"]
    target = runner._stress_target
    fixed = (target.lengths, target.original_norm, target.pairs)
    report = {
        "torch": torch.__version__,
        "device": str(y.device),
        "architecture": platform.machine(),
        "dtype": str(y.dtype),
        "n": len(x),
        "pca_scale_factor": float(factor),
        "snapshots": snapshots,
        "median_forward_ms": median(forward),
        "median_backward_ms": median(backward),
        "fixed_tensor_bytes": sum(t.numel() * t.element_size() for t in fixed),
    }
    if sys.platform in ("darwin", "linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_mib"] = peak / (
            1024**2 if sys.platform == "darwin" else 1024
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
