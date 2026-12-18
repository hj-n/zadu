"""One sharp-range theorem and exact squared targets for three Stress scores."""

from decimal import Decimal, localcontext
from fractions import Fraction as F

from .checks import DATA, ROOT, check, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

KEYS = {
    "stress": "stress",
    "sn_stress": "scale_normalized_stress",
    "nm_stress": "non_metric_stress",
}
SPECS = {alias: read(f"metrics/{key}.json") for alias, key in KEYS.items()}
SPEC = SPECS["stress"]
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = {
    alias: [c for c in read(spec["fixtures"]) if "spike" in c]
    for alias, spec in SPECS.items()
}


def source_hash():
    return source_digest(
        [
            *(PROJECT / "Stress").glob("*.lean"),
            ROOT / "stress_witness.py",
            *(ROOT / spec["fixtures"] for spec in SPECS.values()),
            *(ROOT / f"metrics/{key}.json" for key in KEYS.values()),
        ]
    )


def inputs():
    return [dict(id=c["id"], **c["spike"]) for c in CASES["stress"]]


def squared(n, moved, scale):
    if n < 2 or scale <= 0 or (moved and scale != 1):
        raise ValueError("Invalid Stress witness")
    if moved:
        return {
            "stress": F(2 * (n - 2), n - 1),
            "sn_stress": 1 - F(1, (n - 1) ** 2),
            "nm_stress": 1 - F(2, n),
        }
    return {"stress": F((scale - 1) ** 2), "sn_stress": F(0), "nm_stress": F(0)}


def score_error(value, target, tol):
    """Test a rooted score with rational comparisons, including at zero."""
    actual, eps = F(float(value)), F(str(tol))
    if actual < 0 or not max(0, actual - eps) ** 2 <= target <= (actual + eps) ** 2:
        raise AssertionError(f"Stress differs from the square root of {target}")
    with localcontext() as ctx:
        ctx.prec = 60
        root = (Decimal(target.numerator) / Decimal(target.denominator)).sqrt()
        return float(abs(Decimal.from_float(float(value)) - root))


def exact_targets(answers):
    targets = {}
    for c, a in zip(inputs(), answers, strict=True):
        n, moved, scale = c["n"], c["moved"], c["scale"]
        scores = squared(n, moved, scale)
        factor = F(1, n - 1 if moved else scale)
        expected = dict(
            id=c["id"],
            pairs=n * (n - 1) // 2,
            scale=str(factor),
            squared={alias: str(val) for alias, val in scores.items()},
        )
        coords = dict(
            original=[[1]] + [[0]] * (n - 1),
            projection=([[0], [1]] if moved else [[scale], [0]]) + [[0]] * (n - 2),
        )
        if a != expected or DATA[c["id"]] != coords:
            raise ValueError(f"Exact Stress disagreement for {c['id']}")
        targets[c["id"]] = scores
    for alias, cases in CASES.items():
        spec = SPECS[alias]
        formal = spec["formal_specification"]
        if any(formal[k] != FORMAL[k] for k in ("project", "evidence", "declaration")):
            raise ValueError("Inconsistent joint Stress specification")
        for c, case in zip(inputs(), cases, strict=True):
            if (
                case["id"] != case["dataset"]
                or dict(id=case["id"], **case["spike"]) != c
                or case["params"]
                or "profile" in case
            ):
                raise ValueError("Inconsistent Stress fixture")
            score_error(
                case["expected"][KEYS[alias]],
                targets[c["id"]][alias],
                spec["comparison"]["absolute_tolerance"],
            )
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def compare_fitted(answers):
    targets = exact_targets(answers)
    for alias in ("sn_stress", "nm_stress"):
        spec = SPECS[alias]
        results = [
            check(
                alias,
                case,
                path,
                spec["comparison"]["absolute_tolerance"],
                exact=targets[case["id"]][alias],
            )
            for case in CASES[alias]
            for path in spec["profiles"]["released"]["paths"]
        ]
        error = max(c["max_abs_error"] for c in results)
        print(
            f"{alias} passed {len(results)} API checks, max absolute error {error:.3g}"
        )
    return {key: values["stress"] for key, values in targets.items()}


if __name__ == "__main__":
    verify_rank_metric(
        "stress",
        "Stress.Sharp",
        SPEC,
        CASES["stress"],
        source_hash,
        inputs,
        compare_fitted,
    )
