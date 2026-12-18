"""Audit the sharp Silhouette bounds and replay one-dimensional endpoints."""

from fractions import Fraction as F
from statistics import mean

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

SPEC = read("metrics/internal_validation_measure.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = [c for c in read(SPEC["fixtures"]) if "endpoint" in c]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "IVM").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/internal_validation_measure.json",
        ]
    )


def inputs():
    cases = []
    for case in CASES:
        labels = DATA[case["dataset"]]["labels"]
        cases.append(
            dict(
                id=case["id"],
                n=len(labels),
                k=len(set(labels)),
                endpoint=case["endpoint"],
            )
        )
    return cases


def bounds(n, k):
    if not 2 <= k < n:
        raise ValueError("Expected 2 <= k < n")
    forced = max(0, 2 * k - n)
    return {"lower": F(max(2, forced) - n, n), "upper": F(n - forced, n)}


def witness(n, k, endpoint):
    """Build the extremizers without reading the saved coordinates."""
    bounds(n, k)
    if endpoint == "upper":
        t = max(0, 2 * k - n)
    elif endpoint == "lower":
        t = 1 if k == 2 else max(2, 2 * k - n)
    else:
        raise ValueError("Unknown endpoint")
    sizes = [1] * t + [2] * (k - t)
    sizes[-1] += n - sum(sizes)
    labels, points = [], []
    for c, size in enumerate(sizes):
        labels.extend([c] * size)
        if c < t or endpoint == "upper":
            points.extend([c] * size)
        else:
            points.extend([1] + [0] * (size - 1))
    return points, labels


def row_scores(points, labels):
    """Exact silhouette on the real line with integer coordinates."""
    rows = list(zip(points, labels, strict=True))
    groups = {c: [i for i, t in enumerate(labels) if t == c] for c in set(labels)}
    for i, (x, own) in enumerate(rows):
        if len(groups[own]) == 1:
            yield F(0)
            continue
        means = {}
        for c, ids in groups.items():
            ds = [abs(x - points[j]) for j in ids if j != i]
            means[c] = F(sum(ds), len(ds))
        a = means.pop(own)
        b = min(means.values())
        yield (b - a) / max(a, b) if a or b else F(0)


def exact_targets(answers):
    targets = {}
    for c, case, a in zip(inputs(), CASES, answers, strict=True):
        data = DATA[case["dataset"]]
        points, labels = witness(c["n"], c["k"], c["endpoint"])
        scores = list(row_scores(points, labels))
        target = bounds(c["n"], c["k"])[c["endpoint"]]
        if (
            c["id"] != a["id"]
            or points != a["coordinates"]
            or labels != a["labels"]
            or [[p] for p in points] != data["projection"]
            or labels != data["labels"]
            or case["params"] != {"measure": "silhouette"}
            or list(map(F, a["scores"])) != scores
            or F(a["score"]) != target
            or mean(scores) != target
            or case["expected"]["silhouette"] != float(target)
        ):
            raise ValueError(f"Exact Silhouette disagreement for {c['id']}")
        targets[c["id"]] = ({"silhouette": target}, {})
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "ivm", "IVM.Sharp", SPEC, CASES, source_hash, inputs, exact_targets
    )
