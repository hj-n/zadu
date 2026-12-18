"""External scores from the nonempty cells of one retained partition."""

from collections import Counter
from math import comb, fsum, log, sqrt


def _chance(n, a, b):
    """Expected contributions to H(truth|fit) and H(fit|truth), before / n.

    The intersection size is hypergeometric with fixed margins a and b.
    Start with relative mass 1 at the mode, recurse in both directions
    and normalize once. This avoids large factorials and tiny tail seeds.
    """
    low, high = max(0, a + b - n), min(a, b)
    mode = (a + 1) * (b + 1) // (n + 2)
    weights = [0.0] * (high - low + 1)
    weights[mode - low] = 1.0
    for i in range(mode, high):
        weights[i + 1 - low] = weights[i - low] * (
            (a - i) * (b - i) / ((i + 1) * (n - a - b + i + 1))
        )
    for i in range(mode, low, -1):
        weights[i - 1 - low] = weights[i - low] * (
            i * (n - a - b + i) / ((a - i + 1) * (b - i + 1))
        )
    total = fsum(weights)

    def term(size):
        return (
            fsum(w * r * log(size / r) for r, w in enumerate(weights, low) if r and w)
            / total
        )

    return term(b), term(a)


def _adjusted_mi(n, rows, columns, cells, x, y, method):
    # A singleton partition fixes I at the smaller entropy for every
    # permutation. A single predicted cluster fixes I at zero.
    if len(columns) in (1, n) or len(rows) == n:
        if method == "min" or (method == "geometric" and len(columns) == 1):
            raise ValueError(
                "AMI has a zero adjusted denominator for this average_method"
            )
        return 0.0

    # M(H1,H2) - I can be expressed using conditional entropies.
    # This keeps precision even when I and its expectation approach log(n).
    def residual(left, right):
        if method == "min":
            return min(left, right)
        if method == "max":
            return max(left, right)
        if method == "geometric":
            return (left + right - (sqrt(x) - sqrt(y)) ** 2) / 2
        return (left + right) / 2

    first = fsum(r * log(columns[j] / r) for (_, j), r in cells.items()) / n
    second = fsum(r * log(rows[i] / r) for (i, _), r in cells.items()) / n
    row_counts = Counter(rows.values())
    col_counts = Counter(columns.values())
    terms = [
        (u * v, _chance(n, a, b))
        for a, u in row_counts.items()
        for b, v in col_counts.items()
    ]
    expected_first = fsum(mult * pair[0] for mult, pair in terms) / n
    expected_second = fsum(mult * pair[1] for mult, pair in terms) / n
    return 1 - residual(first, second) / residual(expected_first, expected_second)


def score_partition(truth, fitted, measure, *, average_method="arithmetic", beta=1.0):
    """Score aligned label vectors after applying the selected noise policy."""
    n = len(truth)
    rows = Counter(truth)
    columns = Counter(fitted)
    cells = Counter(zip(truth, fitted, strict=True))
    if len(rows) == len(columns) == len(cells):
        return 1.0
    if measure == "arand":
        # Multiply through by the number of pairs before dividing.
        def pairs(counts):
            return sum(comb(r, 2) for r in counts.values())

        a, b, c = pairs(rows), pairs(columns), pairs(cells)
        total = comb(n, 2)
        return 2 * (total * c - a * b) / (total * (a + b) - 2 * a * b)

    def entropy(margin):
        return fsum(r * log(n / r) for r in margin.values()) / n

    x, y = entropy(rows), entropy(columns)
    if measure == "ami":
        return _adjusted_mi(n, rows, columns, cells, x, y, average_method)

    mi = (
        fsum(r * log(n * r / (rows[i] * columns[j])) for (i, j), r in cells.items()) / n
    )
    if measure == "vmeasure":
        if beta > 1:
            return (1 + 1 / beta) * mi / (x / beta + y) if y else 0.0
        return (1 + beta) * mi / (x + beta * y)
    scale = {
        "min": min(x, y),
        "max": max(x, y),
        "geometric": sqrt(x * y),
        "arithmetic": (x + y) / 2,
    }[average_method]
    if not scale:
        raise ValueError("NMI has a zero denominator for this average_method")
    return mi / scale
