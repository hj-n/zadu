"""Audit class-aware T&C under fixed and shared random priorities."""

from fractions import Fraction as F
from itertools import permutations
from statistics import mean

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

SPEC = read("metrics/class_aware_trustworthiness_continuity.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
RELEASED = [c for c in CASES if c.get("profile") != "reference_only"]


def inputs():
    return [
        dict(
            id=c["id"],
            k=c["params"]["k"],
            ties=c["params"].get("tie_method", "index"),
            **DATA[c["dataset"]],
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "CATNC").glob("*.lean"),
            PROJECT / "NH/Score.lean",
            PROJECT / "LCMC/Score.lean",
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean", "Ties.lean")
            ),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/class_aware_trustworthiness_continuity.json",
        ]
    )


def exact_case(case):
    labels, k = case["labels"], case["k"]
    n = len(labels)
    bound = sum(sorted(range(1, n - k), reverse=True)[:k])

    def row(i):
        others = tuple(j for j in range(n) if j != i)
        same = {j for j in others if labels[i] == labels[j]}

        def distances(points):
            return {
                j: sum((a - b) ** 2 for a, b in zip(points[i], points[j], strict=True))
                for j in others
            }

        dx, dy = distances(case["original"]), distances(case["projection"])

        def values(priority):
            # A stable sort preserves the same priority in both tie blocks.
            x = sorted(priority, key=dx.__getitem__)
            y = sorted(priority, key=dy.__getitem__)
            a, b = set(x[:k]), set(y[:k])
            gain, loss = b - a, a - b

            def quality(order, changes):
                return 1 - F(sum(order.index(j) + 1 - k for j in changes), bound)

            return (
                quality(x, gain - same),
                quality(y, loss & same),
                quality(y, loss - same),
                quality(x, gain & same),
                quality(x, gain),
                quality(y, loss),
                F(len(a & same), k),
                F(len(b & same), k),
                F(len(a & b), k),
            )

        if case["ties"] == "index":
            return values(others)
        if case["ties"] != "expected" or n > 6:
            raise ValueError("Unsupported priority enumeration")
        # Inserting the excluded anchor anywhere gives the same row.
        return tuple(
            map(mean, zip(*(values(p) for p in permutations(others)), strict=True))
        )

    cols = list(zip(*(row(i) for i in range(n)), strict=True))
    scores = list(map(mean, cols))
    return dict(
        scores=scores[:2],
        rows=[list(r) for r in cols[:2]],
        reverse=scores[2:4],
        ordinary=scores[4:6],
        nh=scores[6:8],
        qnx=scores[8],
    )


def exact_targets(answers):
    targets = {}
    for case, answer in zip(inputs(), answers, strict=True):
        if case["id"] != answer["id"]:
            raise ValueError("CA-T&C fixture order changed")
        observed = {
            key: list(map(F, answer[key]))
            for key in ("scores", "reverse", "ordinary", "nh")
        }
        observed["rows"] = [list(map(F, col)) for col in answer["rows"]]
        observed["qnx"] = F(answer["qnx"])
        if observed != exact_case(case):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[case["id"]] = (
            dict(zip(SPEC["outputs"]["global_keys"], observed["scores"], strict=True)),
            dict(zip(SPEC["outputs"]["local_keys"], observed["rows"], strict=True)),
        )
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "ca_tnc", "CATNC.Witness", SPEC, RELEASED, source_hash, inputs, exact_targets
    )
