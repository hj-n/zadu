# Distance-to-Measure

The [measure guide](../../../docs/measures/distance-to-measure.md)
distinguishes the released density L1 score (`topoae`) and the 2.0
reference comparison of pointwise distances (`chazal`). Both theorems
start with squared distances divided by each space's squared diameter.
The assumptions are a zero diagonal and entries in [0, 1]. Each
coordinate sample must have positive diameter to form this matrix.

## P1. TopoAE bandwidth bound

[TopoAE.lean](TopoAE.lean) proves, for σ > 0,

```text
L = 1 + (n − 1) exp(−1/σ)
0 ≤ ∑ᵢ |pᵢ − qᵢ| ≤ 2(n − L)/(n + L) < 2.
```

Each unnormalized kernel sum contains a self-term of one and n − 1
terms in [exp(−1/σ), 1]. Thus every sum belongs to [L, n].

The proof of `normalized_l1` works for any two positive vectors with
entries in [L, U]. Normalize each vector to unit mass. Let S be the
rows where pᵢ ≥ qᵢ, let a be its size and b the size of its complement.
The L1 score is 2[p(S) + q(Sᶜ) − 1]. The two masses satisfy

```text
p(S)  ≤ aU/(aU + bL)
q(Sᶜ) ≤ bU/(bU + aL).
```

Subtracting one from the sum of these fractions gives at most
(U − L)/(U + L). Clearing positive denominators reduces the inequality
to UL(U − L)(a − b)² ≥ 0. Take U = n. This argument uses row bounds
alone and makes no claim that Euclidean samples attain the cap.

## P2. Chazal mass bound

[Chazal.lean](Chazal.lean) accepts a permutation sorting each row,
including the query itself and all duplicates. Let r₀,…,rₙ₋₁ denote
the sorted normalized **squared** distances. For a = nm and k = ⌊a⌋,
the squared pointwise value in the reference domain 1 < a < n is

```text
(∑_{j=0}^{k−1} rⱼ + (a − k) rₖ) / a.
```

The first value is zero because the diagonal is zero and all entries
are nonnegative. At most a − 1 units of weight remain, each on a value
of at most one. Every pointwise distance belongs to [0, √(1 − 1/a)].
The absolute difference of two such values lies in the same interval,
as does the mean. This last comparison is a ZADU extension.

## One sample pair separates both methods

[Witness.lean](Witness.lean) computes the squared diameters 8 and 1
from integer coordinates, verifies the sorting permutations and proves
the following results over the reals.

| Row | Original | Projection |
| ---: | --- | ---: |
| 0 | (1, 1, 1) | 0 |
| 1 | (1, −1, −1) | 0 |
| 2 | (−1, 1, −1) | 1 |
| 3 | (−1, −1, 1) | 1 |

Every original row has sorted squared distances (0, 1, 1, 1) after
normalization. Every projected row has (0, 0, 1, 1). The kernel sums
are constant within each space, so both mass vectors are uniform.
`topoae_zero` yields zero for every positive bandwidth.

For 1/4 < m ≤ 1/2, the projected pointwise value is zero and the
original pointwise value is √(1 − 1/(4m)). Thus `chazal_attains`
reaches the P2 bound throughout this interval, including fractional
last atoms. `counterexample` specializes to m = 1/2 and gives √(1/2).

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_dtm
python -m pytest -q verification/test_dtm.py
```

The [audit](Audit.lean) covers 13 declarations. The real proofs are
separate from the [executable checks](Check.lean). Lean and the
[Python verifier](../../lean_dtm.py) independently compute the rational
inputs to exp or sqrt on twelve [fixtures](../../fixtures/dtm.json).
The [evidence](evidence.json) records those inputs. The checker reads
decimal parameter literals as rational numbers.

For exp, Python halves the exponent into [−1, 0], brackets the value by
the degree 41 and 40 Taylor sums, then squares with outward rounding.
For sqrt it uses integer square roots on a grid of spacing 10⁻⁴⁵.
Rational interval arithmetic propagates the endpoints through the
remaining operations. The full score interval must fit within the
tolerance around the observed float. The [report](../../results/dtm.json)
records a conservative error bound. These numerical routines are tested
separately and are outside the Lean proofs.

Eight TopoAE cases exercise the direct function and NumPy runner.
Four Chazal cases exercise the 2.0 reference only. Use
`python -m verification.lean_dtm --record` to refresh reviewed evidence.
