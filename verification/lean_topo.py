"""Check tie-free grids with disjoint neighbors and zero Topographic Product."""

from fractions import Fraction as F
from functools import cache

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric
from .topo_grid import grid

SPEC = read("metrics/topographic_product.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = [case for case in read(SPEC["fixtures"]) if "grid" in case]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "Topo").glob("*.lean"),
            ROOT / "topo_grid.py",
            ROOT / SPEC["fixtures"],
            ROOT / "metrics/topographic_product.json",
        ]
    )


def inputs():
    return [
        dict(id=c["id"], m=c["grid"], compact=c["compact"], **DATA[c["dataset"]])
        for c in CASES
    ]


def nearest(points, i, m):
    x, y = points[i]
    ds = [(x - u) ** 2 + (y - v) ** 2 for u, v in points]
    if len(set(ds)) != len(ds):
        raise ValueError("Tied distances")
    return ds, sorted(range(len(ds)), key=ds.__getitem__)[1:m]


@cache
def nonunit_terms(m, compact):
    """Check reciprocals with exact fractions before taking any logarithms."""
    data = grid(m, compact)
    terms = []
    for i in range(m * m):
        x, a = nearest(data["original"], i, m)
        y, b = nearest(data["projection"], i, m)
        if set(a) & set(b):
            raise ValueError("Preserved neighbors in cancellation witness")
        terms.append([F(x[t] * y[t], x[j] * y[j]) for j, t in zip(a, b, strict=True)])
    for i, row in enumerate(terms):
        opposite = terms[(i % m) * m + i // m]
        if any(u * v != 1 for u, v in zip(row, opposite, strict=True)):
            raise ValueError("Squared ratios are not reciprocal")
    return sum(u != 1 for row in terms for u in row)


def exact_targets(answers):
    targets = {}
    for c, a in zip(CASES, answers, strict=True):
        m, compact = c["grid"], c["compact"]
        expected = dict(
            id=c["id"],
            n=m * m,
            scale=m if compact else m**3,
            ranks=m - 1,
            nonunit=nonunit_terms(m, compact),
        )
        if (
            a != expected
            or DATA[c["dataset"]] != grid(m, compact)
            or c["params"] != {"k": m - 1}
            or c["expected"] != {"topographic_product": 0}
        ):
            raise ValueError(f"Exact grid disagreement for {c['id']}")
        targets[c["id"]] = ({"topographic_product": F(0)}, {})
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "topo", "Topo.Score", SPEC, CASES, source_hash, inputs, exact_targets
    )
