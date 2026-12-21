# Distance-to-Measure

Choose the quantity you want to preserve. Both methods return a single
`distance_to_measure` score. Lower is better. Either space can be
rescaled uniformly without changing the score.

| Method | Quantity compared at each row | Parameter |
| --- | --- | --- |
| `"topoae"` (default) | Share of the total Gaussian density | `sigma` > 0, default 0.1 |
| `"chazal"` | Distance needed to capture a fraction of the sample, measured by a root mean square | `mass` required, 1/n < mass < 1 |

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).
Both spaces must have positive diameter. Supply only the parameter for
the chosen method. Keep the method and its parameter fixed when ranking
projections.

```python
from zadu import ZADU, make_spec

specs = [make_spec("dtm"), make_spec("dtm", method="chazal", mass=0.5)]
runner = ZADU(specs, original)
scores, chazal = runner.measure(projection)
profile = runner.last_run_info["metrics"][1]["dtm"]
distances = profile["original"]["distances"]
```

## TopoAE density comparison

For each space, let D be the largest pair distance. At row i sum exp(−(dᵢⱼ / D)² /
σ) over all j, including the row itself. Divide these sums by their total across
rows. The resulting vectors p and q assign a share of the total mass to each
original and projected observation, respectively.

Smaller values of `sigma` emphasize shorter distances.

The L1 score is ∑ᵢ |pᵢ − qᵢ|. Half this score is total variation distance. An increase at one row is balanced by decreases elsewhere.
Taking absolute values preserves both contributions. A score of zero establishes
agreement of density shares. Use [Stress](stress.md) to evaluate the pair lengths
themselves.

## Experimental PyTorch loss and refinement

Install `zadu[torch]` and select one DTM specification. This example
starts from a private copy of the quickstart projection.

```py
from zadu import ZADU, make_spec

runner = ZADU([make_spec("dtm", method="topoae", sigma=0.1)], original)
embedding, history = runner.optimize(
    init=projection, steps=1000, lr=0.1, return_history=True
)
score = runner.measure(embedding)[0]["distance_to_measure"]
```

For a trainable float32 or float64 PyTorch tensor `y`, use
`runner.loss(y).backward()`. The loss equals the selected DTM score.
`history["loss"]` and `history["distance_to_measure"]` both include the
initial point and every update. The [coordinate optimizer](stress.md#optimize-coordinates)
defaults to CPU float64 and returns the last update. Only the TopoAE
variant supports [MPS optimization](index.md#training-devices).

TopoAE uses the same density shares as
[density KL](kl-divergence.md#density). The gradient includes changes in
the diameter and the total mass. Tied farthest pairs split the diameter
derivative equally. At equal shares the absolute value has a kink.
Autograd selects zero for that term. Where rounding can affect the sign,
ZADU rechecks the affected differences using the evaluation provider.
This can require an extra distance pass and a device-to-CPU transfer.
Small nonzero differences still contribute.

Pair storage grows quadratically with sample count. Use float64 for
numerical checks. Monitor neighborhood scores separately because even a
[perfect density fit](kl-divergence.md#can-density-kl-miss-a-change-in-every-nearest-neighbor)
can change every nearest neighbor.

### Optimizing the Chazal comparison

Choose a fixed `mass` in (1/n, 1). For example, with 2,000 rows,
`mass=0.1` uses the 200 nearest observations including the query.

```py
spec = make_spec("dtm", method="chazal", mass=0.1)
runner = ZADU([spec], original)
embedding, history = runner.optimize(init=projection, steps=1000, return_history=True)
```

The loss averages the absolute differences between [normalized profiles](#chazal-comparison).
Each step recomputes the projected neighborhoods and the diameter.
The selected distances and the diameter stay in the gradient calculation.
Membership is constant between changes in distance order. At a cutoff
tie, all points at the boundary share the remaining weight equally,
including any fractional weight. Tied farthest pairs share the diameter
derivative equally.

A zero radius or a zero absolute difference uses a zero subgradient.
This can leave an embedding with coincident points stationary even at
[maximum error](#when-the-two-scores-disagree). Try a different start
in that case. A good fit at one mass can give a poor fit at another.
Use `measure()` with several specifications to check other scales.

## How bandwidth limits the score

For n observations and bandwidth σ > 0, each kernel sum lies between
L and n. The self-term contributes one to the lower bound.

```text
L = 1 + (n − 1) exp(−1/σ)
0 ≤ TopoAE score ≤ 2(n − L)/(n + L) < 2
```

For n = 100 the upper bound is about 1.960 at σ = 0.1 and 0.099 at
σ = 10. Large bandwidths limit how much the mass vectors can differ.
Compare projections at the same bandwidth. The formula gives an upper
bound without claiming that every dataset can attain it.

## Chazal comparison

Chazal et al. define a pointwise distance. For a sample of n observations
with equal weights, sort each row of distances in ascending order, starting
at index 1. Include the query itself and all duplicates. With m = `mass`,
t = nm and k = ⌊t⌋, the pointwise distance in the original units is

```text
rᵢ = √((∑ⱼ₌₁ᵏ dᵢⱼ² + (t − k) dᵢ,ₖ₊₁²) / t).
```

For example, t = 2.5 gives full weight to the first two squared distances
and half weight to the third. The cutoff uses the decimal representation
of `mass`, so 100 rows at `mass=0.07` take exactly seven distances.

**ZADU defines the comparison between spaces.** Divide each profile by
its own diameter and average the absolute changes at corresponding rows.
The first unit of weight falls on a zero distance, so

```text
score = (1/n) ∑ᵢ |rᵢ(original)/D(original) − rᵢ(embedded)/D(embedded)|
0 ≤ score ≤ √(1 − 1/(nm)).
```

## Inspecting the profiles

```python
from zadu.measures import distance_to_measure as dtm

result, info = dtm.measure(
    original, projection, method="chazal", mass=0.5, return_info=True
)
normalized = info["embedded"]["normalized"]
```

For Chazal, `original` and `embedded` each contain `distances`, `diameter`
and `normalized`. The runner provides the same details in `last_run_info`.
If a raw value overflows float64, its entry is `None`. On overflow or
underflow to zero during conversion, multiply `scaled_distances` and
`scaled_diameter` by 2 raised to `exponent` in higher precision to recover
the units. For TopoAE, the direct function returns `density` in each space
with `return_info=True`. Neither method provides a local score.

The direct function still accepts positional `sigma`, `distance_matrices`
and `densities`. Supply at most one cache pair, ordered original then
embedded. Each distance matrix must be finite, symmetric, nonnegative,
n by n, with zero diagonal and positive diameter. TopoAE also accepts
positive finite density vectors of length n summing to one within 10⁻¹².

The NumPy runner shares distance rows across requested masses. For small
masses it sorts only the nearest distances needed by the largest mass.
It still checks the entire row when computing the diameter. TopoAE shares
density vectors with density KL at the same bandwidth.

When temporary memory permits, the runner can store the upper triangle of
Euclidean distance blocks for both DTM methods and density KL. It reconstructs
each row in column order before summing. The corresponding resources report
`algorithm="triangular_profiles"` and the shared `distance_cells` count in
`last_run_info`. The count includes both halves of each diagonal block.
The temporary blocks are discarded after the profiles are built.
Lower memory budgets can use repeated passes over smaller blocks.

## When the two scores disagree

Project the four vertices of a regular tetrahedron onto two locations.

| Row | Original coordinates | Projected coordinate |
| ---: | --- | ---: |
| 0 | (1, 1, 1) | 0 |
| 1 | (1, −1, −1) | 0 |
| 2 | (−1, 1, −1) | 1 |
| 3 | (−1, −1, 1) | 1 |

Every row has the same density share of 1/4 in each space, so the
TopoAE score is **zero for every positive bandwidth**. The first two
normalized distances are (0, 1) in the original and (0, 0) in the
projection. At m = 1/2, the Chazal comparison reaches its **maximum
of 1/√2**. The same coordinates attain the corresponding upper bound
for every 1/4 < m ≤ 1/2.

## Verification

Lean proves both bounds and checks the four-point example from its
coordinates. Run `python -m verification.lean_dtm` to audit the proofs,
compare exact inputs to the exponential and square root, and check the
numerical scores against rational intervals. Both methods run through the direct
function and the NumPy runner.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dtm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/ef24f534194a3f884d455431525d247c8ae1c5df/src/zadu/measures/distance_to_measure.py) · [Distance kernels](https://github.com/hj-n/zadu/blob/ef24f534194a3f884d455431525d247c8ae1c5df/src/zadu/kernels/dtm.py)

## References

- [Michael Moor, Max Horn, Bastian Rieck, Karsten Borgwardt (2020). Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). Section 5.1.3, density evaluation.
- [Moor et al., Topological Autoencoders, evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L236). Sample masses and L1 comparison.
- [Hyeon Jeon, Hyung-Kwon Ko, Soohyun Lee, Jaemin Jo, Jinwook Seo (2022). Uniform Manifold Approximation with Two-phase Optimization](https://doi.org/10.1109/VIS54862.2022.00025). Section 4.1, distribution measures.
- [Frédéric Chazal, David Cohen-Steiner, Quentin Mérigot (2011). Geometric Inference for Probability Measures](https://doi.org/10.1007/s10208-011-9098-0). Definition 3.2, p. 739, pointwise distance.
