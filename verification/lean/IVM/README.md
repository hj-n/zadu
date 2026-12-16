# Sharp finite-sample bounds for the mean Silhouette

[IVM.sharp](Sharp.lean) proves one result about the `silhouette` option.
For N observations and K nonempty classes, 2 ≤ K < N, let h = max(0, 2K − N).
The sample mean S satisfies

```text
−1 + max(2, h)/N  ≤  S  ≤  1 − h/N.
```

Both endpoints occur on the real line for **every** admissible N and K.
The bounds hold in any pseudometric space. Distinct rows may occupy the
same location. Labels, class sizes and coordinates may vary when finding
the extrema. A particular fixed partition or data set can have tighter
bounds. The result identifies the minimum and maximum and makes no
claim about every intermediate value.

## Definition and reduction

[Score.lean](Score.lean) represents each class by a positive size and
an indexed list of points. Each row participates once in the mean.
For a row i in a class of size m > 1, let aᵢ be its mean distance to the
other m − 1 members. The sum includes a zero self-distance. Let bᵢ be
the smallest mean distance to any other class. Then

```text
sᵢ = (bᵢ − aᵢ) / max(aᵢ, bᵢ).
```

A singleton gets zero. When both distances vanish the score is zero
as well, using Lean's convention for division by zero. See the
[measure guide](../../../docs/measures/internal-validation-measure.md)
for the source of the row definition.

Set wᵢ = 1 + sᵢ, W_C = ∑_{i in C} wᵢ and W = ∑_C W_C. Each wᵢ is in
[0, 2], and a singleton contributes exactly 1. If there are t singletons,
N ≥ t + 2(K − t), so t ≥ h. Consequently h ≤ W ≤ 2N − h. The main
remaining step is **W ≥ 2**, including when there are fewer than two
singletons. [Bounds.lean](Bounds.lean) combines the inequalities using
S = (W − N)/N.

## Why the shifted sum is at least two

For a nonsingleton class C of size m, write d_C(z) for the mean distance
from z to C, and r_C = ∑_{i in C} aᵢ / (2m).
[Scatter.lean](Scatter.lean) proves

```text
aᵢ ≤ m r_C,       r_C ≤ d_C(z),       d(z, u) ≤ d_C(z) + d_C(u).
```

For the first inequality, the distances incident on i also occur in
the sums of the other rows. For the second, sum the triangle inequality
through z over all ordered pairs of distinct members. The third follows
by averaging the triangle inequality over C. A nonsingleton class with
r_C = 0 already contributes at least 2, since all its aᵢ vanish.

### No singleton

[Ordinary.lean](Ordinary.lean) assumes W < 2 for contradiction. All
radii are then positive. Select the two classes with smallest radii
r ≤ R. Every row of the first has bᵢ ≥ R and every row of the second
has bᵢ ≥ r. For 0 ≤ t ≤ R and bᵢ ≥ t, the proof uses

```text
4R² wᵢ ≥ t(4R − aᵢ).
```

For wᵢ ≥ 1 the inequality follows immediately. Otherwise aᵢ > 0 and
wᵢ = bᵢ/aᵢ. Multiplying by aᵢ reduces the bound to t(aᵢ − 2R)² ≥ 0.
Summing with t = R in the first class and t = r in the second gives
respective contributions of at least 2 − r/R and r/R. Their sum
contradicts W < 2.

### A singleton at z

[Singleton.lean](Singleton.lean) again assumes W < 2. After removing the
singleton, the remaining shifted sum is less than 1. There can be no
other singleton or zero-radius class. Each remaining row has wᵢ < 1,
so bᵢ = wᵢ aᵢ. For each remaining class C set

```text
q_C = d_C(z)/r_C ≥ 1,       Q = ∑_C q_C.
```

For a row i in C, if its minimizing rival is the singleton then
d(z, i) = bᵢ ≤ Q bᵢ. For any other minimizing rival B,

```text
d(z, i) ≤ bᵢ + d_B(z) = bᵢ + q_B r_B ≤ (1 + q_B)bᵢ ≤ Q bᵢ.
```

The final step uses q_C ≥ 1 and B ≠ C. Now d(z, i) ≤ Q wᵢ m r_C.
Summing within C gives q_C ≤ Q W_C. Summing over the remaining classes
and dividing by Q > 0 forces their shifted sum to be at least 1,
a contradiction.

## Constructions attaining both endpoints

[Construction.lean](Construction.lean) and [Sharp.lean](Sharp.lean)
place t singletons first, assign two rows to each remaining class,
and put any surplus in the last class.

- **Upper endpoint.** Take t = h. Give each class its own distinct
  coordinate and place every member there. Each nonsingleton row scores 1.
- **Lower endpoint for K ≥ 3.** Take t = max(2, h). Place the singletons
  at 0, 1, …, t − 1. In every remaining class put one row at 1 and
  all others at 0. Every nonsingleton row has aᵢ > 0 and bᵢ = 0,
  hence scores −1.
- **Lower endpoint for K = 2.** Put a singleton at 0. In the other
  class put one row at 1 and N − 2 rows at 0. The singleton and the
  row at 1 both score zero. The other N − 2 rows score −1.

## Reproduce

After [Lean setup](../README.md#reproduce), run from the checkout root

```sh
python -m verification.lean_ivm
python -m pytest -q verification/test_ivm.py
```

[Audit.lean](Audit.lean) reports the dependencies of 42 declarations.
[Check.lean](Check.lean) builds the endpoint layouts with the same size
and coordinate functions used by the proof and calculates rational row
scores. The [Python checker](../../lean_ivm.py) reconstructs all twelve
[recorded cases](evidence.json) and compares the sample means with both
released NumPy entry points.

The [tests](../../test_ivm.py) also exercise both endpoints for all
406 choices of N and K with 3 ≤ N ≤ 30 and 2 ≤ K < N. These checks cover
selected floating-point executions. The formal result concerns exact
Silhouette values. The other two IVM options retain numerical checks.
