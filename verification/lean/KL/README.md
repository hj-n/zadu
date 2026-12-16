# Kullback–Leibler divergence

The released `kl_div` score compares two density vectors. P1 covers this
score. P2 and P3 concern the SNE and t-SNE reference definitions for 2.0.
Only the density cases run through the released API.

## P1. Density KL and TopoAE distance

[Density.lean](Density.lean) uses the [TopoAE definition](../DTM/TopoAE.lean).
For n rows, positive σ and squared distances normalized to [0, 1] with
a zero diagonal, let f and g be the raw kernel sums, p and q their unit-mass
versions and D = ∑ᵢ |pᵢ − qᵢ|. With natural logs,

```text
L = 1 + (n − 1) exp(−1/σ)
D²/2 ≤ KL(p ‖ q) ≤ D log(n/L).
```

For the lower bound ([Pinsker's inequality](https://arxiv.org/abs/1206.6544)),
write δ = p − q and r(t) = p − tδ. The derivative of
KL(p ‖ r(t)) − t²D²/2 is t(∑ᵢ δᵢ²/rᵢ(t) − D²). The expression in
parentheses is nonnegative by summing (|δᵢ| − D rᵢ(t))²/rᵢ(t).
The function starts at zero.

For the upper bound add the nonnegative reverse KL. The two normalization
constants cancel in ∑ᵢ δᵢ log(fᵢ/gᵢ) because ∑ᵢ δᵢ = 0. Each raw sum is
between L and n, so each absolute log ratio is at most log(n/L). The two
bounds give `same_zero`. The rank reversal in the
[guide](../../../docs/measures/kl-divergence.md) is a separate Python
interval check.

## P2. A common perplexity for all input rows

[Perplexity.lean](Perplexity.lean) excludes self and subtracts each row's
minimum squared distance. This leaves its probabilities unchanged. For
gaps d, define p(b) ∝ exp(−bd), b = 1/(2s²), entropy H(b) and perplexity
exp(H(b)). When c > b ≥ 0,

```text
(c − b)(H(b) − H(c)) = c KL(p(c) ‖ p(b)) + b KL(p(b) ‖ p(c)).
```

A nonconstant row has different distributions at b and c. P1's lower
bound makes the right side strictly positive. At b = 0 the row is
uniform over all n − 1 neighbors. As b tends to infinity it converges to
the uniform distribution on the rᵢ nearest ties. Continuity of x log x
at zero gives the perplexity limit rᵢ.

Including both limiting distributions, a common target k is possible
exactly when maxᵢ rᵢ ≤ k ≤ n − 1. Each row may have its own bandwidth.
For a nonconstant row, every interior target has a unique positive finite
width. A constant row always gives n − 1. These statements concern exact
distributions and leave numerical solver convergence open.

## P3. Two local minima under t-SNE rescaling

[Scale.lean](Scale.lean) constructs six input points in three pairs
`2e_g ± e_(g+3)` for g = 1, 2, 3, using the standard basis of six-dimensional
space. Within-pair squared distance is 4 and cross-pair squared distance
is 10. Choosing β = log(100)/6 gives one probability 100/104 and four
probabilities 1/104 per input row. Their common perplexity is
104 / 100^(100/104), strictly between 1 and 5.

Symmetrization gives pᵢⱼ = cᵢⱼ/624 on the 30 ordered off-diagonal pairs,
where partners have count 100 and others count 1. Take the projection
y = (0, 11, 13, 14, 16, 17) and multiply it by t > 0. Normalize
1/(1 + t²(yᵢ − yⱼ)²) over those same pairs to get qᵢⱼ(t). Then

```text
F(t) = KL(p ‖ q(t)) = ∑ᵢⱼ pᵢⱼ log pᵢⱼ − log(∏ᵢⱼ qᵢⱼ(t)^cᵢⱼ) / 624.
```

At rational t the product is rational. Lean compares the products exactly
and lifts those inequalities to the reals by monotonicity of log.

```text
F(1/25) > F(2/25) < F(2/5) > F(4/5) < F(1).
```

Continuity gives a minimum on each of [1/25, 2/5] and [2/5, 1]. Each
interval contains a value strictly below both endpoints. Its minimum
therefore lies in the interior. This proves at least two distinct local
minima and rules out assuming a single valley in a global scale search.
The five samples do not locate the minima or certify a global solution.

## Reproduce

From the checkout root after [Lean setup](../README.md), run

```sh
python -m verification.lean_kl_div
python -m pytest -q verification/test_kl_div.py
```

[Audit.lean](Audit.lean) reports the axioms of the 23 declarations.
[Check.lean](Check.lean) exports exact squared distances and input tie
counts for all 12 fixtures, plus the 30 ordered Student probabilities at
each of the five scales. The [Python checker](../../lean_kl_div.py)
recomputes those quantities and compares them with the
[recorded evidence](evidence.json).

For the seven density cases, Python bounds exponentials using the DTM
interval code. It reduces logarithms to [1, 2] and bounds the positive
series for 2 atanh((x − 1)/(x + 1)) with outward rounding and a geometric
tail. It compares both released paths against the resulting intervals.
The five reference-only cases exercise the proposed pair distributions.
The Lean proofs apply to the mathematical definitions. The comparisons
test specific inputs and do not verify floating-point code in general.
