# Neighbor Dissimilarity in Lean

## P1. Finite bounds and an exact maximum for k = 1

Use n aligned rows and a common `1 ≤ k < n`. Let L = max(0, 2k − n).
The two neighbor sets at distinct anchors each have at least k members,
so their union fits in n rows only if their intersection has at least L
members. Neither anchor can occur in the intersection. This gives
U = min(k, n − 2) for the directed upper limit and U = n − 2 for the
undirected union. The latter can have more than k neighbors per row.

The [general bound](Bounds.lean) applies to arbitrary rank rows. Each
off-diagonal change in similarity is at most (U − L)/k in magnitude.
There are n(n − 1) ordered off-diagonal entries. Thus `ND.bounds` gives

```text
0 ≤ ND ≤ √(n(n − 1)) (U − L) / k.
```

`ND.full` proves ND = 0 for k = n − 1. The entrywise bound need not be
attainable because the entries come from a single graph.

### Why the one-neighbor maximum is smaller

[ND.one_upper](One.lean) assumes symmetric distances and ascending row ID
for ties. The edge key (distance, i + j) is symmetric. Within a row it
induces exactly the specified tie order. A triangle or four-cycle in the
undirected union would have a greatest edge under this key. Each endpoint
has a smaller incident edge on that cycle, so neither could have selected
the greatest one. Ties between nonincident edges do not affect this argument.

Consequently adjacent rows have no shared neighbor, and two distinct rows
share at most one. Let dᵢ be the union degree and sᵢ the number of other
rows that share a neighbor with i. Then sᵢ ≤ n − 1 − dᵢ. Fix an anchor a.
Counting possible two-step paths from a gives
$s_a \le \sum_{j \in N(a)}(d_j - 1) \le \sum_{j \ne a}(d_j - 1)$,
since every degree is positive.
Adding the individual bounds on the other n − 1 rows yields
∑ᵢ sᵢ ≤ (n − 1)(n − 2). The directed graph is a subgraph of this union.
Each sign of the difference has squared norm bounded by the count for the
corresponding space.

[ND.one_attained](Extremum.lean) and [ND.one_maximum](Proofs.lean)
certify the exact maximum in both modes

```text
max ND(n, 1) = √((n − 1)(n − 2)).
```

It is attained on a line. With zero-based row IDs set xᵢ = 0 and
yᵢ = floor((n − 1 − i)/2). Coincident observations remain eligible
neighbors. In X every nonzero row selects row 0. In Y rows are paired
from the end, leaving row 0 alone when n is odd. No two nonzero rows in
Y share a neighbor. All (n − 1)(n − 2) ordered pairs of distinct nonzero
rows therefore contribute one unit to the same squared norm.

## P2. Replication and unboundedness

[ND.replication](Copies.lean) covers any k. In both spaces every copy
must preserve its top-k sets and select no rows from another copy.
The shared matrices then consist of m identical diagonal blocks with
zeros elsewhere. Each squared norm is multiplied by m, so ND is
multiplied by √m. Duplicating rows at the same coordinates need not
satisfy the premise.

[ND.unbounded](Extremum.lean) proves that for every finite real threshold
there is an input above it in either mode, already at k = 1. The proof
uses the family that attains the exact one-neighbor maximum.

## Exhaustive checks for intermediate k

The [small-instance search](../../nd_maxima.py) is a separate computation
for unrestricted Euclidean dimension. It enumerates graphs for n ≤ 5.
The entries below are **squared** maxima. No general closed form is
asserted for 1 < k < n − 1.

| n | k | Directed ND² | Undirected ND² |
| ---: | ---: | ---: | ---: |
| 4 | 2 | 4 | 5 |
| 5 | 2 | 13/2 | 10 |
| 5 | 3 | 2 | 8/3 |

To see why the search covers the possible graphs, retain only the
one-way arcs of each directed selection. Along an arc i → j the
kth edge key at i is at least the key of {i,j}, which strictly exceeds
the kth key at j. A directed cycle of one-way arcs is therefore impossible.

Conversely, remove sinks of this acyclic graph first. Order all unordered
pairs by placing mutual choices first, one-way choices next in the order
their source was removed, and unchosen pairs last. At every vertex all
chosen edges precede all unchosen edges. Break remaining ties arbitrarily.

The search realizes this order in Euclidean space by giving each pair
a distinct positive integer weight w, decreasing with distance order.
In a separate coordinate block for the pair, both endpoints put w on
the same axis. All other rows put w on private axes. Every row has the
same squared norm C and the pair has squared distance 2(C − w²).
Thus the ordering is realizable without ties. The search compares all
ordered pairs of count patterns, including identical patterns. The [tests](../../test_nd.py) recompute each optimum from the
resulting coordinates.

## P3. What does zero mean?

Fix the graph mode, aligned row IDs and a common `1 ≤ k < n`. Each row
selects its k closest other rows. In directed mode these are its neighbors.
In undirected mode add every row that selected the anchor. All edges
are binary. The [executable](Check.lean) breaks distance ties by row ID.

Let C count the common neighbors of each pair of distinct rows within
one space, with zeros on the diagonal, and set S = C/k. For D = Sₓ − Sᵧ,
the [score](Score.lean) is the square root of the larger of the sums of
squares of its positive and negative parts. Both sums include the full
matrix. Each vanishes exactly when the corresponding entrywise
inequality holds. Together the inequalities force Sₓ = Sᵧ.

- `ND.zero_iff` proves that ND = 0 exactly when Sₓ = Sᵧ.
- `ND.zero_iff_counts` gives the equivalent integer test Cₓ = Cᵧ for valid k.

### A counterexample with no distance ties

The [witness](Witness.lean) uses k = 1 and squared distances on the real
line with integer coordinates. The rows have the same identities in both
spaces.

| Row | Original coordinate | Projected coordinate | Original nearest row | Projected nearest row |
| --- | ---: | ---: | --- | --- |
| A | 0 | 0 | B | C |
| B | 1 | 7 | A | D |
| C | 7 | 1 | D | A |
| D | 9 | 9 | C | B |

Every row gets a different neighbor. In either space each neighbor ID
occurs exactly once, so no two distinct rows share a neighbor. Both
cleared matrices are zero. The pairs are mutual, so the example also
works for the undirected union.

`ND.no_ties` verifies that every anchor sees distinct distances to the
other rows. `ND.counterexample` proves that all four neighbor sets change
and ND is zero in both modes. Lean checks the pairings from the coordinates
using kernel reduction. The example establishes that ND cannot certify
preservation of the original neighbor lists.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_nd
python -m verification.nd_maxima
python -m pytest -q verification/test_nd.py
```

The first command builds the proofs, [audits dependencies](Audit.lean) and
checks the [recorded evidence](evidence.json) against independent Python
sets and exact fractions. It compares changed neighbor sets, equality
of the cleared counts, the squared bound and the rational squared score on 16 inputs.
The [API checks](../../results/nd.json) cover ten undirected and six
directed inputs through both the direct function and the NumPy runner.
The directed binary graph is the development default.

Zero must match exactly. For a nonzero score, the verifier squares the
endpoints of a nonnegative tolerance interval and checks that it contains
the exact squared target. The tolerance is the smaller of the public absolute
tolerance and two ULPs at the nearest binary64 value. This is a regression
criterion for these examples. The reported error uses a high-precision decimal
square root. The formal theorem concerns the mathematical definition.
The numerical checks cover the tested inputs. Run
`python -m verification.lean_nd --record` to refresh the exact evidence
after a reviewed change.
