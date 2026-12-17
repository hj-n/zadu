"""Audit the shared-ID theorem and separately replay the released rank pairing."""

from fractions import Fraction as F
from functools import cache
from statistics import mean

from .checks import DATA, ROOT, check, check_design, read
from .lean_common import (
    PROJECT,
    implementation_error,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)
from .lean_topo import nearest, nonunit_terms
from .topo_grid import grid

SPEC = read("metrics/procrustes.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
TOL = SPEC["comparison"]["absolute_tolerance"]
FIXTURES = read(SPEC["fixtures"])
CASES = [c for c in FIXTURES if "side" in c and "profile" not in c]
MATCHED = [c for c in FIXTURES if "side" in c and c.get("profile") == "reference_only"]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "Proc").glob("*.lean"),
            *(PROJECT / "Topo" / f"{name}.lean" for name in ("Grid", "Rank", "Score")),
            ROOT / "topo_grid.py",
            ROOT / "proc_grid.py",
            ROOT / SPEC["fixtures"],
            ROOT / "metrics/procrustes.json",
        ]
    )


def inputs():
    return [dict(id=c["id"], m=c["side"]) for c in CASES]


def centered(values):
    mu = mean(map(F, values))
    return [v - mu for v in values]


@cache
def geometry(m):
    """Sort all points before checking horizontal and vertical line fits."""
    data = grid(m)
    x, y = data["original"], data["projection"]
    s = m**3
    energies, released = [], []
    for i in range(len(x)):
        _, a = nearest(x, i, m)
        _, b = nearest(y, i, m)
        if (
            set(a) & set(b)
            or any(x[j][1] != x[i][1] for j in a)
            or any(y[j][0] != y[i][0] for j in b)
        ):
            raise ValueError("Unexpected grid neighborhoods")
        for d in (0, 1):
            offsets = {F(y[j][d], s) - x[j][d] for j in a}
            if len(offsets) != 1:
                raise ValueError("The matched neighborhood moved nonrigidly")
        u = centered([x[j][0] for j in a])
        v = centered([F(y[j][1], s) for j in b])
        energy = sum(t * t for t in u)
        if energy <= 0:
            raise ValueError("Degenerate input neighborhood")
        energies.append(energy)
        # With independent lists, the best fit of these lines has one of two signs.
        released.append(
            min(
                sum((p - sign * q) ** 2 for p, q in zip(u, v, strict=True))
                for sign in (-1, 1)
            )
            / energy
        )
    return min(energies), mean(released)


def exact_targets(answers):
    targets = {}
    for c, ref, a in zip(CASES, MATCHED, answers, strict=True):
        m = c["side"]
        energy, released = geometry(m)
        axis = [i * m * m + i * i for i in range(m)]
        expected = dict(
            id=c["id"],
            axis=axis,
            divisor=m**3,
            min_energy=str(energy),
            matched="0",
            released=str(released),
        )
        coords = {
            "original": [[u, m**3 * v] for u in axis for v in axis],
            "projection": [[u, v / m**3] for u in axis for v in axis],
        }
        if (
            a != expected
            or c["params"] != {"k": m - 1}
            or ref["side"] != m
            or ref["dataset"] != c["dataset"]
            or ref["params"] != {"k": m - 1, "matched": True}
            or DATA[c["dataset"]] != coords
        ):
            raise ValueError(f"Exact Procrustes disagreement for {c['id']}")
        for case, score in ((c, released), (ref, F(0))):
            targets[case["id"]] = ({"procrustes": score}, {})
            implementation_error(case["expected"], {}, targets[case["id"]], TOL)
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def compare_joint(answers):
    targets = exact_targets(answers)
    for c in MATCHED:
        check_design("proc", c, TOL, exact=targets[c["id"]])
        # Dividing the second layout by a positive constant cancels in Q.
        nonunit_terms(c["side"], False)
        topo = dict(
            id=c["id"],
            dataset=c["dataset"],
            params={"k": c["side"] - 1},
            expected={"topographic_product": 0.0},
        )
        for path in SPEC["profiles"]["released"]["paths"]:
            check("topo", topo, path, TOL)
    print(f"{len(MATCHED)} matched fits and {2*len(MATCHED)} TP calls passed")
    return targets


if __name__ == "__main__":
    verify_rank_metric(
        "proc", "Proc.Witness", SPEC, CASES, source_hash, inputs, compare_joint
    )
