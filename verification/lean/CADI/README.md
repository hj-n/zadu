# Sharp bound for the CADI pair mean

[CADI.sharp](Sharp.lean) fixes one anchor and one target class of size
m ≥ 2. In each space every endpoint has a nonzero displacement from the
anchor. The two finite dimensions can differ. The exact mean over all
unordered pairs of distinct target rows lies between 0 and
⌊m²/4⌋ / (m(m − 1)/2). Both endpoints are attainable.

For example, put the anchor at 0 and five endpoints at 1, 2, 3, 4, 5.
Keep the anchor fixed and move the first two endpoints to −1, −2.
Exactly six pairs now span the anchor, so the mean is 6/10. The argument
below rules out a larger value even in higher dimensions.

## Why this bound holds

[Normalize the displacements](Rays.lean) to unit vectors xᵢ and yᵢ.
For a pair i, j let a = xᵢ · xⱼ and b = yᵢ · yⱼ. Define zᵢ by taking all
coordinate products of xᵢ and yᵢ. These are unit vectors and
cᵢⱼ = zᵢ · zⱼ = ab. The inequality

    (a − b)² + 2cᵢⱼ + (1 − cᵢⱼ²) ≤ 2

follows from (1 − a²)(1 − b²) ≥ 0. Sum over ordered pairs, including
the zero-loss diagonal. Write M = ‖Σᵢ zᵢ‖² = Σᵢⱼ cᵢⱼ and
D = Σᵢⱼ (1 − cᵢⱼ²). To bound the total loss we need a lower bound
on 2M + D. The parity of m matters here.

For a fixed row tⱼ = cᵢⱼ consider

    (Σⱼ tⱼ)² + Σⱼ (1 − tⱼ²).

The quadratic terms cancel for each coordinate separately. We can
[round each coordinate to a sign](Round.lean) without increasing this
expression. At signs the expression is an integer square, at least
δ² where δ = m − 2⌊m/2⌋. In particular an odd number of signs cannot
sum to zero.

Each squared row sum is at most M by Cauchy–Schwarz. Averaging the
row inequalities gives δ² ≤ M + D/m. Since m ≥ 2 and D ≥ 0,
2M + D ≥ 2δ². The [ordered sum](Bounds.lean) of squared cosine changes
is therefore at most 2m² − 2δ² = 8⌊m²/4⌋. The unit loss divides by
four and each unordered pair occurs twice. CADI.unordered verifies
this conversion.

For equality, start with all directions positive on a line and
[reverse exactly ⌊m/2⌋ directions](Sharp.lean). Each pair crossing
the split contributes one and all other pairs contribute zero.
Keeping all directions unchanged gives zero.

## Reproduce the checks

Run `python -m verification.lean_cadi` at the repository root.
[Audit.lean](Audit.lean) lists the dependencies to check.
[Check.lean](Check.lean) enumerates unordered pairs from integer
coordinates and records [exact rational results](evidence.json).
The Python reference uses the cosine law. All eight line examples are
compared with the direct function and the runner in `sampling="exact"`
mode. The numerical suite checks sampled draws separately.
A random sample can overrepresent pairs crossing the split, so the
theorem gives no tighter per-run limit for the sampler.
