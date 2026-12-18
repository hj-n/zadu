"""One adapter for direct functions and the public NumPy runner."""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from zadu import ZADU, ExecutionConfig
from zadu.registry import METRIC_BY_ALIAS

from .cadi_witness import line
from .gi_witness import layout
from .mrre_witness import witness
from .proc_grid import compressed_grid
from .reference import calculate
from .stress_witness import spike
from .topo_grid import grid

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


DATA = read("fixtures/datasets.json")
DATA["mrre_witness"] = witness()
DATA["mrre_only_neighbor"] = dict(original=[[0], [1]], projection=[[1], [1]])
for case in read("fixtures/gi.json"):
    if "coordinates" in case:
        DATA[case["dataset"]] = case["coordinates"]
    if "kite" in case:
        DATA[case["dataset"]] = layout(**case["kite"])
for case in read("fixtures/cadi.json"):
    if "line" in case:
        DATA[case["dataset"]] = line(**case["line"])
    if "coordinates" in case:
        DATA[case["dataset"]] = case["coordinates"]
for case in read("fixtures/stress.json"):
    if "spike" in case:
        DATA[case["dataset"]] = spike(**case["spike"])
for case in (
    read("fixtures/ivm.json")
    + read("fixtures/l_tnc.json")
    + read("fixtures/c_evm.json")
    + read("fixtures/dtm.json")
    + read("fixtures/kl_div.json")
    + read("fixtures/pr.json")
    + read("fixtures/srho.json")
    + read("fixtures/stress.json")
    + read("fixtures/sn_stress.json")
    + read("fixtures/nm_stress.json")
):
    if "coordinates" in case:
        DATA[case["dataset"]] = case["coordinates"]
for case in read("fixtures/proc.json"):
    if "coordinates" in case:
        DATA[case["dataset"]] = case["coordinates"]
    elif "side" in case:
        DATA[case["dataset"]] = compressed_grid(case["side"])
for case in read("fixtures/topo.json"):
    if "coordinates" in case:
        DATA[case["dataset"]] = case["coordinates"]
    elif "grid" in case:
        DATA[case["dataset"]] = grid(case["grid"], case["compact"])


@contextmanager
def seeded(seed):
    if seed is None:
        yield
        return
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


@contextmanager
def trace_walks(events):
    """Observe partitions, without replacing the sampler, clustering or score."""
    from zadu.measures.utils.snc_cpu import SNCCPU

    clustering = SNCCPU._clustering

    def capture(self, mode, indices, random_state=None):
        labels = clustering(self, mode, indices, random_state)
        events.append((mode, indices.tolist(), labels.tolist()))
        return labels

    with patch.object(SNCCPU, "_clustering", capture):
        yield


def execute(alias, case, path):
    metric = METRIC_BY_ALIAS[alias]
    data = DATA[case["dataset"]]
    x, y = (
        np.array(data[name], dtype=np.float64) for name in ("original", "projection")
    )
    label = np.array(data["labels"]) if metric.needs_label else None
    params = case["params"]
    events = []
    if case.get("profile") == "reference_only":
        raise ValueError("Reference-only parameters cannot enter the public API")
    with (
        seeded(case.get("seed")),
        threadpool_limits(limits=1),
        trace_walks(events) if alias == "snc" else nullcontext(),
    ):
        if path == "direct":
            kwargs = {"emb": y, **params}
            if "orig" in metric.inputs:
                kwargs["orig"] = x
            if label is not None:
                kwargs["label"] = label
            if metric.supports_local:
                kwargs["return_local"] = True
            result = metric.load().measure(**kwargs)
            scores, points = result if metric.supports_local else (result, None)
        elif path == "runner":
            obj = ZADU(
                [{"id": alias, "params": params}],
                x,
                return_local=True,
                execution=ExecutionConfig(backend="numpy", dtype="float64"),
            )
            (scores,), (points,) = obj.measure(y, label=label)
        else:
            raise ValueError(path)
    if metric.supports_local != (points is not None):
        raise AssertionError("Unexpected local result")
    if alias == "snc" and len(events) != 2 * params["iteration"]:
        raise AssertionError("Incomplete partition trace")
    return scores, points or {}, events


def compare_values(observed, target, tol):
    if set(observed) != set(target):
        raise AssertionError((set(observed), set(target)))
    errors = []
    for key in target:
        a, b = np.asarray(observed[key]), np.asarray(target[key], dtype=float)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError(f"Invalid value or shape for {key}")
        np.testing.assert_allclose(a, b, rtol=0, atol=tol, err_msg=key)
        errors.append(float(np.max(np.abs(a - b))))
    return max(errors, default=0.0)


def check(alias, case, path, tol, *, exact=None):
    scores, local, events = execute(alias, case, path)
    expected, rows = calculate(
        alias,
        DATA[case["dataset"]],
        case["params"],
        events=events,
        seed=case.get("seed", 0),
    )
    if alias != "snc":
        compare_values(expected, case["expected"], tol)
    if alias == "snc":
        # The independent replay must mark precisely the same unobserved rows.
        for key, reference in rows.items():
            mask = np.isnan(reference)
            if not np.array_equal(mask, np.isnan(local[key])):
                raise AssertionError(f"Unexpected SnC observation mask for {key}")
            if mask.any():
                local[key] = np.asarray(local[key])[~mask]
                rows[key] = np.asarray(reference)[~mask]
    error = max(compare_values(scores, expected, tol), compare_values(local, rows, tol))
    if alias in {"stress", "sn_stress", "nm_stress"} and "spike" in case:
        from .lean_stress import KEYS, recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]][alias]
        error = score_error(scores[KEYS[alias]], exact, tol)
        expected = case["expected"]
    elif alias == "srho":
        from .lean_srho import recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = score_error(scores["spearman_rho"], exact, tol)
    elif alias == "pr":
        from .lean_pr import recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = score_error(scores["pearson_r"], exact, tol)
    elif alias == "kl_div" and case["params"].get("method", "density") == "density":
        from .lean_kl_div import recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = score_error(scores["kl_divergence"], exact, tol)
        # Report the same rational enclosure used for the error. A scalar
        # float reference can lose the sign of a very small divergence.
        expected = {"kl_divergence": float(sum(exact) / 2)}
        if exact[0] > 0 and scores["kl_divergence"] <= 0:
            raise AssertionError("A positive density KL vanished")
    elif alias == "dtm":
        from .lean_dtm import recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = score_error(scores["distance_to_measure"], exact, tol)
    elif alias == "nd":
        from .lean_nd import recorded_targets, score_error

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = score_error(scores["neighbor_dissimilarity"], exact, tol)
    elif (
        alias in {"mrre", "lcmc", "nh", "ca_tnc", "dsc"}
        or (alias == "l_tnc" and case["params"].get("cvm", "dsc") == "dsc")
        or (alias == "ivm" and "endpoint" in case)
        or (alias == "topo" and "grid" in case)
        or (alias == "proc" and "side" in case)
        or (alias == "cadi" and "line" in case)
        or (alias == "gi" and ("kite" in case or case["dataset"] == "thin_share"))
    ):
        from .lean_common import implementation_error

        if alias == "mrre":
            from .lean_mrre import recorded_targets
        elif alias == "lcmc":
            from .lean_lcmc import recorded_targets
        elif alias == "l_tnc":
            from .lean_l_tnc import recorded_targets
        elif alias == "gi":
            from .lean_gi import recorded_targets
        elif alias == "cadi":
            from .lean_cadi import recorded_targets
        elif alias == "proc":
            from .lean_proc import recorded_targets
        elif alias == "topo":
            from .lean_topo import recorded_targets
        elif alias == "ivm":
            from .lean_ivm import recorded_targets
        elif alias == "dsc":
            from .lean_dsc import recorded_targets
        elif alias == "ca_tnc":
            from .lean_ca_tnc import recorded_targets
        else:
            from .lean_nh import recorded_targets

        if exact is None:
            exact = recorded_targets()[case["id"]]
        error = implementation_error(scores, local, exact, tol)
        if alias in {"topo", "proc", "gi"}:
            # The numerical reference above can introduce rounding error.
            # Report the exact target used to compute the recorded error.
            expected = {key: float(value) for key, value in exact[0].items()}
    record = {
        "case": case["id"],
        "path": path,
        "expected": expected,
        "scores": scores,
        "local_keys": sorted(local),
        "max_abs_error": error,
    }
    if alias == "kl_div":
        record.update(case["params"])
        if record.setdefault("method", "density") == "density":
            record.setdefault("sigma", 0.1)
        elif record["method"] == "tsne":
            record.setdefault("scale", "none")
    if alias == "dtm":
        record.update(case["params"])
        if record.setdefault("method", "topoae") == "topoae":
            record.setdefault("sigma", 0.1)
    if alias == "cadi":
        record.update(case["params"])
        record.setdefault("sampling", "uniform_triplets")
        record.setdefault("scale", "unit")
    if alias in {"l_tnc", "ivm"}:
        record.update(case["params"])
        if record.get("measure") == "davies_bouldin":
            record.setdefault("p", 2)
            record.setdefault("q", 1)
    if alias == "c_evm":
        record.update(case["params"])
        if record["clustering"] == "dbscan":
            record.setdefault("noise_policy", "exclude")
        if record["measure"] in ("ami", "nmi"):
            record.setdefault("average_method", "arithmetic")
        elif record["measure"] == "vmeasure":
            record.setdefault("beta", 1)
    if alias == "mrre":
        record["normalization"] = case["params"]["normalization"]
    if alias == "nd":
        record["graph_mode"] = case["params"]["graph_mode"]
    if alias in {"ca_tnc", "mrre", "lcmc", "nh", "nd", "proc", "dsc"}:
        record["tie_method"] = case["params"]["tie_method"]
    if events:
        record["partitions"] = len(events)
        record["mode"] = case["params"]["mode"]
        record["compared_rows"] = {key: len(value) for key, value in rows.items()}
    return record


def check_design(alias, case, tol, *, exact=None):
    events = case.get("events", ())
    target, _ = calculate(alias, DATA[case["dataset"]], case["params"], events=events)
    compare_values(target, case["expected"], tol)
    if alias == "dtm":
        from .lean_dtm import recorded_targets, score_error

        score_error(target["distance_to_measure"], recorded_targets()[case["id"]], tol)
    elif (alias == "proc" and "side" in case) or (alias == "cadi" and "line" in case):
        from .lean_common import implementation_error

        if alias == "cadi":
            from .lean_cadi import recorded_targets
        else:
            from .lean_proc import recorded_targets

        if exact is None:
            exact = recorded_targets()[case["id"]]
        implementation_error(target, {}, exact, tol)
    elif alias == "gi" and case["dataset"] == "thin_share":
        from .lean_common import implementation_error
        from .lean_gi import recorded_targets

        if exact is None:
            exact = recorded_targets()[case["id"]]
        implementation_error(target, {}, exact, tol)
    elif alias == "snc" and case["dataset"] in {"snc_five", "snc_five_swapped"}:
        from .lean_common import implementation_error
        from .lean_snc import recorded_targets

        if exact is None:
            exact = recorded_targets()[case["id"]]
        implementation_error(target, {}, exact, tol)
    return case["id"]


def check_regions(case, tol):
    from zadu.measures import gap_index

    from .reference import gap

    data = DATA[case["dataset"]]
    x, y = data["original"], data["projection"]
    faces = gap.empty_circles(y)
    floor = case["params"].get("denominator_floor", 0.0)
    _, rows = gap.reference(x, y, faces, denominator_floor=floor)
    result = gap_index.compute(np.array(x, float), np.array(y, float), **case["params"])
    actual = {
        tuple(sorted(face)): [p, q, d]
        for face, p, q, d in zip(
            result.triangles,
            result.original_relative_areas,
            result.embedded_relative_areas,
            result.deformations,
            strict=True,
        )
    }
    if len(actual) != len(result.triangles):
        raise AssertionError("Repeated region")
    # Area shares and the deformation computed from those shares have separate
    # error sources. A tiny denominator amplifies even a small share error.
    shares = {key: pair[:2] for key, pair in actual.items()}
    error = compare_values(shares, {key: pair[:2] for key, pair in rows.items()}, tol)
    observed = {key: triple[2] for key, triple in actual.items()}
    recomputed = {key: (q - p) / max(p, q, floor) for key, (p, q) in shares.items()}
    formula_error = compare_values(observed, recomputed, tol)
    independent = compare_values(
        observed, {key: triple[2] for key, triple in rows.items()}, tol
    )
    return {
        "share_error": error,
        "formula_error": formula_error,
        "deformation_error": independent,
        "deformation_atol": tol,
    }
