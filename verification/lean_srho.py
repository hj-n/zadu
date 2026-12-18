"""Audit Spearman correlation with average ties and changing nearest rows."""

from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric
from .lean_pr import geometry

SPEC = read("metrics/spearman_rho.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])


def inputs():
    return [
        dict(
            id=c["id"],
            original=DATA[c["dataset"]]["original"],
            projection=DATA[c["dataset"]]["projection"],
            groups=c.get("groups"),
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "SRho").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/spearman_rho.json",
        ]
    )


def centered(values):
    """Twice the deviation of each average rank from (m + 1)/2."""
    counts = Counter(values)
    ranks = {}
    below = 0
    for v in sorted(counts):
        ranks[v] = 2 * below + counts[v] - len(values)
        below += counts[v]
    return [ranks[v] for v in values]


def products(x, y):
    a, b = centered(x), centered(y)
    aa = sum(v * v for v in a)
    bb = sum(v * v for v in b)
    if min(aa, bb) <= 0:
        raise ValueError("Constant distance ranks")
    return [aa, bb, sum(v * w for v, w in zip(a, b, strict=True))]


def signed_square(v):
    return v * abs(v)


def score_error(value, target, tol):
    """The map r -> r |r| is strictly increasing on the whole real line."""
    actual, eps = F.from_float(float(value)), F(str(tol))
    if not signed_square(actual - eps) <= target <= signed_square(actual + eps):
        raise AssertionError("Spearman correlation outside tolerance")
    # Only the reported magnitude of the error uses a rounded square root.
    with localcontext() as ctx:
        ctx.prec = 60
        root = (Decimal(abs(target.numerator)) / target.denominator).sqrt()
        return float(
            abs(Decimal.from_float(float(value)) - (-root if target < 0 else root))
        )


def exact_targets(answers):
    targets = {}
    for c, case, a in zip(inputs(), CASES, answers, strict=True):
        x, y = (geometry(c[k]) for k in ("original", "projection"))
        aa, bb, ab = products(x["squared"], y["squared"])
        if (
            c["id"] != a["id"]
            or a["pairs"] != len(x["squared"])
            or [aa, bb, ab] != a["products"]
            or x["nearest"] != a["original"]
            or y["nearest"] != a["projection"]
        ):
            raise ValueError(f"Exact Spearman disagreement for {c['id']}")
        g = c["groups"]
        if g is not None:
            if aa != bb or ab >= aa or len(c["original"]) != 3 * g:
                raise ValueError("Invalid triple construction")
            for space, ids in ((x, (1, 0, 1)), (y, (2, 2, 0))):
                if space["nearest"] != [[3 * i + j] for i in range(g) for j in ids]:
                    raise ValueError("Unexpected nearest row in triple")
        target = F(signed_square(ab), aa * bb)
        score_error(
            case["expected"]["spearman_rho"],
            target,
            SPEC["comparison"]["absolute_tolerance"],
        )
        targets[c["id"]] = target
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "srho", "SRho.Limit", SPEC, CASES, source_hash, inputs, exact_targets
    )
