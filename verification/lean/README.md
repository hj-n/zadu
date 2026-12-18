# Trustworthiness and Continuity in Lean

Lean checks six properties of the exact T&C score. The [evidence](evidence.json)
records the theorem names, axiom dependencies and rational outputs. The
[Python report](../results/tnc.json) covers the development NumPy implementation
on ten inputs. It does not assert that every Python execution meets the specification.

## What was proved

Take n aligned observations and 1 ≤ k ≤ n − 2. At each anchor, order the other
rows by distance with a priority order for ties. Ranks start at 1. Rank 0
is reserved for the anchor, even when other observations coincide with it.

| Property | Lean declaration | Guarantee |
| --- | --- | --- |
| P1. Normalization | [normalization](TNC/Rank.lean) | For every base rank row there is a target ranking attaining the bound. No target ranking exceeds it. The bound is positive and has the two closed forms below. |
| P2. Boundedness | [boundedness](TNC/Score.lean) | Every row mean and the overall mean lie in [0, 1], in either direction. |
| P3. Perfect preservation | [perfect and perfect_both](TNC/Score.lean) | T = 1 exactly when C = 1, exactly when every anchor has identical top-k sets under every priority in the policy. |
| P4. Directional duality | [duality](TNC/Score.lean) | Swapping spaces exchanges T and C. This follows by definition because C applies the same penalty in reverse. |
| P5. Rank invariance | [rank_invariance](TNC/Order.lean) and [square_order](TNC.lean) | Preserving the strict comparisons among candidates in each row preserves both scores, with the same priority policy. Squaring nonnegative distances preserves these comparisons. |
| P6. Ties | [tie_handling and mean_relabel](TNC/Ties.lean) | Under shared uniform priorities, a joint row permutation leaves global scores unchanged and permutes local scores accordingly. Identical spaces yield (1, 1) even with duplicates. Without ties, the result equals index order. |

### Why the bound is sharp

In the [paper notation](../../docs/measures/trustworthiness-continuity.md#definition)
only gained neighbors contribute to T. In `penalty`, truncated natural subtraction
gives zero for the shared neighbors, so we can sum over the entire projected
top-k set. Take the reverse rank order to select the k largest original ranks.
Only ranks above k contribute. Their sum of excesses is

- `k(2n − 3k − 1)/2` for `2k < n`,
- `(n − k)(n − k − 1)/2` for `2k ≥ n`.

The proof bounds each excess by a common allowance plus its excess above that
allowance. This bounds the sum for any selection of k rows. Reversal attains
the bound for one anchor. The theorem makes no simultaneous attainability
claim across all anchors in a single Euclidean layout.

### Distance and tie conventions

[Order.lean](TNC/Order.lean) defines the position of a candidate by counting
earlier candidates in lexicographic order on (distance, priority). In 0.5.4
the priority is the row ID and the public API requires `2k < n`.
The development default uses the larger domain above and averages scores over
uniform priorities. It uses the same priority order for both spaces before
selecting neighbors. This coupling is a ZADU design choice.

Lean enumerates orders on all n rows. For a fixed anchor, each order of the
other rows occurs exactly n times, once for each possible anchor position.
The independent Python reference enumerates just the other rows. The
executable comparison limits enumeration to seven observations. The proofs
have no such size limit.

## Reproduce

With elan on PATH and Python 3.10 or later, start in the repository root.
Lake reads [lean-toolchain](lean-toolchain) and [lake-manifest.json](lake-manifest.json).

```bash
python -m pip install -e .
cd verification/lean
lake exe cache get $(awk '/^import Mathlib\./ {print $2}' TNC/*.lean MRRE/*.lean LCMC/*.lean NH/*.lean ND/*.lean CATNC/*.lean LTNC/*.lean DTM/*.lean KL/*.lean DSC/*.lean PR/*.lean SRho/*.lean IVM/*.lean)
cd ../..
python -m verification.lean_tnc
```

This builds the proofs, checks the transitive axiom dependencies in
[Audit.lean](Audit.lean) and runs [Check.lean](Check.lean) on integer
coordinates from the [fixtures](../fixtures/trustworthiness_continuity.json).
Lean receives only the ID, coordinates, k and tie policy. It computes
squared distances and evaluates the same functions used in the proofs.

The [adapter](../lean_tnc.py) checks every rational value against independent
Python fractions and the global scores against the fixed targets. The
ten cases also run through both ZADU entry points. The comparison
converts binary64 results to exact fractions before taking the absolute
error. The threshold is `1e-14` with zero relative tolerance. Four cases use shared priorities
and six use row ID priority.

The audit permits `propext`, `Classical.choice` and `Quot.sound`.
The proofs establish the properties of the Lean definitions. Interpreting
the sources, parsing coordinates, evaluating examples and running NumPy
are separate steps. No theorem covers binary64 rounding or Python code.

After reviewing a specification change, refresh the exact evidence with
`python -m verification.lean_tnc --record` and then update the numerical
report with `python -m verification.tnc --record`. The proof sources, build
configuration, specification and fixture inputs are hashed together.
Routine Python checks use the recorded targets without installing Lean.
