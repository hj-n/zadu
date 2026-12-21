# Pearson Correlation

Pearson correlation measures the linear association between original and projected
pair lengths.

`pearson_r` ranges from −1 to 1. A value near 1 indicates strong positive linear association. A value near zero indicates little linear association. The sign matters. A perfect positive correlation allows a shift and a positive rescaling of the distance vector.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "pr"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Center both vectors by subtracting their respective means to obtain a and b.
Compute r = (a · b) / (‖a‖₂ ‖b‖₂). At least three rows and nonconstant pair
distances in each space are required. Equal locations in distinct rows contribute
their zero distance.

Use [normalized Stress](stress.md) when the size of the distance errors matters.
Use [Spearman correlation](spearman-rho.md) for monotone association.

## Experimental PyTorch loss and refinement

Install `zadu[torch]` and select one `pr` specification. To refine the
quickstart projection with full-batch Adam, use the same
[coordinate optimizer](stress.md#optimize-coordinates) as Stress.

```py
from zadu import ZADU

runner = ZADU([{"id": "pr"}], original)
embedding, history = runner.optimize(
    init=projection, steps=200, lr=0.1, return_history=True
)
score = runner.measure(embedding)[0]["pearson_r"]
```

`runner.loss(y)` accepts a float32 or float64 PyTorch tensor and returns
**1 − r**. A correlation of −1 gives loss 2, zero gives 1 and +1 gives 0.
The implementation centers the two pair vectors, normalizes each to unit
length and computes half their squared Euclidean difference. This preserves
small losses near perfect positive correlation. `history["loss"]` and
`history["pearson_r"]` include the starting value and every updated value.
The latter is recovered as one minus the loss.

- A uniform rescaling preserves the score. It changes the gradient and can
  change optimization speed. Consider rescaling the Adam learning rate with
  the starting coordinates.
- Constant distances in either space make the loss undefined. This can
  happen with distinct points, for example at the vertices of a regular
  simplex. Distinct rows at the same location remain in the computation.
  Their projected norm uses a zero gradient at coincidence.
- For nearly equal lengths the calculation recovers small differences on
  the CPU using higher precision and retains the differentiable distance
  changes. This path can be slow. Gradients can grow very large as distance
  variation approaches zero. Use float64 for validation.
- At perfect negative correlation the loss is maximal but its gradient can
  vanish. Use a different starting layout if optimization stalls there.
  Always check local measures if preserving nearby points matters.

## What does a perfect score allow?

Take a triangle with vertices (0, 0), (3, 0), (3, 4) and project them
to 0, 1, 3. In row-pair order (0, 1), (0, 2), (1, 2), the lengths
change from (3, 5, 4) to (1, 3, 2). Each length decreases by two,
so the centered vectors agree and `pearson_r` is 1. Preserving only
the order is weaker. Changing (1, 3, 2) to (1, 101, 100) keeps all
three ranks but gives a Pearson correlation of about 0.870.

Pair selection can even change the sign. For (0, 1, 3) projected to
(0, 3, 1), the three lengths change from (1, 3, 2) to (3, 1, 2),
giving −1. Flattening both complete distance matrices, including their
zero diagonals, gives +1/3. ZADU has excluded self-pairs since 0.5.0.

## Numerical behavior

`pr` has no score parameters and returns one global value. The NumPy
runner and standalone function rescale each vector before accumulating
centered products. Merging blocks accounts for differences between
block means. Stress retains its own distance units.

For Euclidean pairs used only by Pearson, extreme coordinates can be
rescaled before distance computation. When the range of either distance
vector is at most 0.1% of its maximum, an extra pass can recover
differences lost to rounding. It uses exact differences of squared
lengths from the supplied coordinates and higher precision square roots.
This threshold selects a calculation method. Only genuinely constant
lengths make the correlation undefined for otherwise valid inputs.

The standalone function accepts a pair of finite, nonnegative, symmetric
`n × n` distance matrices with zero diagonals, or precomputed pair
statistics. Supplied distances take precedence over coordinates. If
rounding has already made every off-diagonal entry identical, the
function raises `ValueError`. Pass the coordinates alone to let ZADU
check the original differences.

## Can every nearest neighbor change?

Yes. Even a correlation arbitrarily close to 1 can coexist with zero
nearest-neighbor overlap. Take six points on a line with L > 5. Each
column tracks the same observation before and after projection.

| Row ID | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input | 0 | 1 | 3 | L | L + 1 | L + 3 |
| Projection | 0 | 3 | 1 | L | L + 3 | L + 1 |
| Nearest row in the input | 1 | 0 | 1 | 4 | 3 | 4 |
| Nearest row in the projection | 2 | 2 | 0 | 5 | 5 | 3 |

Every nearest neighbor is unique. The two triples move farther apart
as L increases, while the changes within each triple stay the same.
For these 15 pairs, the correlation is exactly

```text
r = 1 − 80 / (9(L − 2)² + 80).
```

| L | Pearson correlation | Rows retaining their nearest neighbor |
| ---: | ---: | ---: |
| 10 | 0.878049 | 0/6 |
| 100 | 0.999075 | 0/6 |
| 1000 | 0.999991 | 0/6 |

For any ε > 0, every L > max(5, 80/ε) gives 1 − ε < r < 1.
When local relationships matter, check neighbor identities directly
alongside the correlation.

## Verification

The [Lean proof](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/PR)
derives the formula from the six coordinates and checks the unique
nearest neighbor of every row. The three examples above also run through
both NumPy entry points.

The reference computes centered products of explicit pair lists. It includes
coincident rows, uniform scaling and layouts with reordered pairs.
The 11 inputs include a five-dimensional example where one diagonal
entry of the identity matrix increases by 2⁻⁵². Swapping the first two
rows changes which four pairs are longer. Exactly one long pair is
common to both vectors, giving −1/4. The fixture scales both spaces
by 2⁵² to represent the coordinates as integers.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/pr.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/a6b1a31e4ebd7ea63e7cc8408844db1f22a0a671/src/zadu/measures/pearson_r.py)

## References

- [Karl Pearson (1896). VII. Mathematical contributions to the theory of evolution.—III. Regression, heredity, and panmixia](https://doi.org/10.1098/rsta.1896.0007). Section 4(b), pp. 264–265, product moments.
- [Xin Geng, De-Chuan Zhan, Zhi-Hua Zhou (2005). Supervised Nonlinear Dimensionality Reduction for Visualization and Classification](https://doi.org/10.1109/TSMCB.2005.850151). Section IV.A.1, equation (3), distance vectors.
- [Cody N. Heiser, Ken S. Lau (2020). A Quantitative Framework for Evaluating Single-Cell Data Structure Preservation by Dimensionality Reduction Techniques](https://doi.org/10.1016/j.celrep.2020.107576). Figure 1B and Distance Metric Calculations, upper triangle of pair distances.
