"""Audit the Label T&C aggregation and check exact DSC examples."""

from fractions import Fraction as F
from itertools import combinations
from math import comb
from statistics import mean

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

SPEC = read("metrics/label_trustworthiness_and_continuity.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = [c for c in read(SPEC["fixtures"]) if c["params"].get("cvm", "dsc") == "dsc"]


def inputs():
    cases = []
    for c in CASES:
        d = DATA[c["dataset"]]
        ids = {label: i for i, label in enumerate(sorted(set(d["labels"])))}
        cases.append(
            dict(
                id=c["id"],
                original=d["original"],
                projection=d["projection"],
                labels=[ids[a] for a in d["labels"]],
                classes=len(ids),
                strict=c["params"]["tie_method"] == "strict",
                author=c["params"]["dsc_scale"] == "author",
            )
        )
    return cases


def source_hash():
    return source_digest(
        [
            *(PROJECT / "LTNC").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/label_trustworthiness_and_continuity.json",
        ]
    )


def pair_scores(points, labels, strict):
    """Compare squared distances using integer sums and cross multiplication."""
    groups = {
        c: [v for v, a in zip(points, labels, strict=True) if a == c]
        for c in sorted(set(labels))
    }
    totals = {c: tuple(map(sum, zip(*rows, strict=True))) for c, rows in groups.items()}

    def numerator(point, c):
        return sum(
            (len(groups[c]) * v - s) ** 2 for v, s in zip(point, totals[c], strict=True)
        )

    for a, b in combinations(groups, 2):
        hits = 0
        for own, other in [(a, b), (b, a)]:
            for point in groups[own]:
                left = numerator(point, own) * len(groups[other]) ** 2
                right = numerator(point, other) * len(groups[own]) ** 2
                hits += left < right or (not strict and left == right and own < other)
        yield F(hits, len(groups[a]) + len(groups[b]))


def aggregate(x, y):
    pairs = list(zip(x, y, strict=True))
    if not pairs or any(not (0 <= a <= 1 and 0 <= b <= 1) for a, b in pairs):
        raise ValueError("Expected at least one pair with both scores in [0,1]")
    differences = [a - b for a, b in pairs]
    sizes = [sum(d > 0 for d in differences), sum(d < 0 for d in differences)]
    scores = [1 - mean(max(F(0), sign * d) for d in differences) for sign in (1, -1)]
    n = len(differences)
    lower = F((n + 1) // 2, n)
    if not (
        sum(sizes) <= n
        and min(scores) >= 0
        and lower <= max(scores) <= 1
        and sum(scores) >= 1
    ):
        raise ValueError("Joint bounds failed")
    return sizes, scores, lower


def exact_targets(answers):
    targets = {}
    for c, a in zip(inputs(), answers, strict=True):
        x, y = (
            pair_scores(c[key], c["labels"], c["strict"])
            for key in ("original", "projection")
        )
        sizes, scores, lower = aggregate(x, y)
        if c["author"]:
            # The linear transform doubles each one-sided loss. The joint
            # bound applies to the unscaled accuracy scores only.
            scores = [2 * score - 1 for score in scores]
        if (
            a["id"] != c["id"]
            or a["pairs"] != comb(c["classes"], 2)
            or a["sizes"] != sizes
            or list(map(F, a["scores"])) != scores
            or (a["lower"] is not None if c["author"] else F(a["lower"]) != lower)
        ):
            raise ValueError(f"Exact reference disagreement for {c['id']}")
        targets[c["id"]] = (
            dict(zip(SPEC["outputs"]["global_keys"], scores, strict=True)),
            {},
        )
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "l_tnc", "LTNC.Bounds", SPEC, CASES, source_hash, inputs, exact_targets
    )
