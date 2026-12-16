# Class-Aware Trustworthiness and Continuity

The proofs reuse [T&C ranks and penalties](../TNC/Rank.lean) for
1 ≤ k ≤ n − 2. Each anchor ranks all other observations, then applies
the class filter. Each direction divides its penalty by the ordinary
row bound, the sum of the largest min(k, n − 1 − k) excess ranks.

## P1. Recovering ordinary T&C

Write A for class-aware trustworthiness and B for class-aware continuity.
[Score.lean](Score.lean) partitions the ordinary penalty at each anchor
by whether the neighbor has the anchor's label. Averaging gives

- T(X,Y) = A(X,Y) + B(Y,X) − 1
- C(X,Y) = B(X,Y) + A(Y,X) − 1

A different-class gain is charged by A(X,Y). A same-class gain becomes
a same-class loss when the spaces are reversed, so B(Y,X) accounts
for the remaining penalty. The same argument applies to continuity.
Both complementary scores are at most one. Hence T ≤ A ≤ 1 and C ≤ B ≤ 1.
The [ordinary bounds](../TNC/Score.lean) supply the lower bound zero.

## P2. When both scores equal one

[Perfect.lean](Perfect.lean) proves that A = B = 1 exactly when every
gained neighbor has the anchor's label and every lost neighbor has a
different label, at every anchor and every priority in the average.
Unchanged neighborhoods satisfy this condition too.

Let Q_NX be the mean fraction of neighbors retained. A replaced neighbor
can raise the same-class count by at most one. Therefore

- NH(Y) − NH(X) ≤ 1 − Q_NX
- NH(Y) − NH(X) = 1 − Q_NX if and only if A = B = 1
- Q_NX = LCMC + k/(n − 1)

All terms use the same rankings. A singleton priority gives `index`.
For `expected`, use the same permutation in both spaces and average all
terms over permutations. In particular, recompute NH and overlap for
each priority. The standalone NH and LCMC functions use `index`.

## A tie-free example

[Witness.lean](Witness.lean) checks squared distances directly from
the following integer coordinates with k = 1.

| ID | X | Y | Label | Nearest in X | Nearest in Y |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | (0, 0) | (0, 0) | 0 | 1 | 2 |
| 1 | (1, 0) | (1, 2) | 1 | 0 | 3 |
| 2 | (1, 2) | (1, 0) | 0 | 3 | 0 |
| 3 | (0, 2) | (0, 2) | 1 | 2 | 1 |

Every nearest neighbor moves from rank 1 to rank 3. Each ordinary
penalty reaches the bound 2. All gains match the anchor's class and
all losses have a different label. Thus T = C = 0, A = B = 1 and
the reverse class-aware scores both equal zero. NH rises from 0 to 1,
Q_NX = 0 and LCMC = −1/3. Tie resolution cannot change the example.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_ca_tnc
python -m pytest -q verification/test_ca_tnc.py
```

The verifier [audits nine declarations](Audit.lean) and checks
[exact rational outputs](evidence.json) against an independent
[Python calculation](../../lean_ca_tnc.py). Lean enumerates full
priorities for `expected` inputs of at most six rows. Python enumerates
the other n − 1 IDs per anchor, since each such order extends to exactly
n full orders. The proof has no enumeration limit.

Seven inputs exercise both [released NumPy paths](../../results/ca_tnc.json)
with row-index ties and 2k < n. Four additional inputs cover the 2.0
reference, including shared priorities, coincident rows and k = n − 2.
The numerical comparisons cover both global scores and their pointwise
arrays on those released cases. The formal proofs concern the exact
definitions. Use `python -m verification.lean_ca_tnc --record` to refresh
the evidence after a reviewed change.
