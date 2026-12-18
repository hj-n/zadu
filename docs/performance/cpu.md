# CPU computation details

Use this page to interpret diagnostic fields from a [runner](../backends.md#inspect-a-run).
For timing a workload, start with the [performance guide](index.md).
The chosen algorithm depends on the data, the requested measures and the
[memory budget](../guides/execution.md).

## Neighbor selection and rank queries

For NumPy neighbor resources, `details` records how many rows needed refinement
and how many had a tie across the stored cutoff. When different requests share
a table, the cutoff is the largest requested width.

The NumPy provider can accelerate exact Euclidean prefixes in several ways.

- For small inputs, a block partition selects one extra candidate per
  row to check the cutoff. The provider rechecks any possible split tie
  or uncertain order using the full row. See `batch_rows` and
  `batch_fallback_rows` for the two counts.
- In one or two dimensions, a tree finds candidates in the maximum
  coordinate distance. The Euclidean distance to every omitted point
  is at least the radius of that search. The provider accepts a prefix
  only when its cutoff is strictly inside that radius after rounding
  bounds and the order is unambiguous. It scans the full row otherwise.
  See `tree_rows` and `tree_fallback_rows` for the two counts.
- On bounded integer grids, `grid_gram` indicates that squared norms and
  dot products fit exactly in binary64, including intermediate sums.
  For other eligible coordinates, `symmetric_tiles` indicates reuse of
  transposed distance blocks within the working memory budget.
- On large inputs with short neighbor lists, a compiled scan can keep
  the first k candidates in order and track the nearest excluded distance.
  Equal distances retain row order. A tie across the cutoff, an uncertain
  comparison or too many insertions sends the row to the general selector.
  The `insertion_rows` counter reports successful scans.
- `sampled_rows` counts rows where a subset provides an upper bound on
  the kth distance. Every entry is checked against that bound, including
  possible ties. The sample affects runtime only.

For Euclidean data, NumPy can reuse one traversal for expected T&C or
CA-T&C and the index ranks needed by MRRE or an index-based T&C request.
The two resources identify each other in `details["shared_with"]`. The
`expected_tnc` build time includes the shared work. The separate
`rank_comparisons` record then has zero build time.

For narrow neighborhoods, the runner can count ranks for selected points.
For bounded integral squared distances, a histogram can count each
distance and record how many rows with that distance appeared earlier.
This gives both the rank interval and the index-based rank.
It includes the entire tie group at the cutoff. The `orig_refinement`
and `emb_refinement` entries report rows evaluated by direct counting
(`selected_rows`), integer histograms (`histogram_rows`), or a return to
full ordering (`fallback_rows`). Wide neighborhoods can use full ordering
from the start. The `dyadic_cache` flag records reuse of integer coordinates
for exact comparisons when the working memory allows it.

When computing cross-space ranks, NumPy can use the same bounded distance
blocks as the neighbor search. On large inputs with narrow neighborhoods
it can count comparisons in a compiled loop. This avoids allocating a
Boolean array for each requested distance. For non-grid data it can
also pack a row of candidate distances once for all requested ranks.
Every distance up to the largest requested value plus its rounding
margin is retained. A sample only estimates whether the extra copy
will pay off. Zero-distance ties still use the original row indices.
The first call may include Numba compilation or loading a cached kernel. With JIT disabled the
provider counts using NumPy. Both paths refine ambiguous comparisons.

For expected T&C and class-aware T&C, when no tie crosses the cutoff in
either space, membership is fixed. Each selected point contributes the
positive part of its mean rank minus k. A tie across the cutoff still
uses the shared-priority expectation, including all boundary candidates.

When only one space has a tie across k, the runner can sum integer
contributions over a common denominator and divide once. In the
direction with fixed membership it sums the positive excesses of the
possible ranks. In the other direction it weights each tied point by
the fraction of places left in its group, provided its opposite rank
is unique. Coupled ties and sums outside the exact integer range use
the general rational calculation.

## Density profiles

NumPy shares Euclidean distance blocks across DTM and density-based KL
requests, including multiple bandwidths and Chazal masses. Check the
profile resource's `details["distance_method"]` to see which distances
were used.

- `condensed_pairs` copies an existing pair vector into triangular
  blocks when the units match and the blocks fit in working memory.
  This adds zero distance evaluations. A profile request alone does
  not allocate the pair vector.
- `integer_grid` computes squared distances with exact dot products on
  sufficiently large, bounded integer inputs, then takes square roots.
  This also works for Gaussian densities in smaller row blocks when
  there is room for a vector of squared norms.
- `cdist` evaluates ordinary Euclidean distances. The blockwise paths
  retain `hypot` for extreme ranges and `geodesic` for geographic data.

Triangular blocks restore the original column order before summing
each row. The profile does not modify distances used by other measures.

## Ordering pairs

For in-memory Spearman correlation and Non-Metric Stress, the runner
orders the original pair distances once. It assigns each exact tie the
average of its first and last ranks. Both measures can then use the same
permutation for every projection. The original `pair_order` resource
reports its method in `details["ordering"]`.

- `verified_uint16` uses compact keys to propose an order. Large vectors
  can use a compiled counting sort that writes the pair IDs and distances
  together. The runner checks every adjacent pair of the original
  floating-point distances and discards the proposed order if any decrease.
- `verified_buckets` distributes large vectors into value ranges, then
  corrects their order by comparing the original distances. It checks
  the final order and falls back to general sorting if too many entries
  need moving. The first call can include Numba compilation. Disabling
  JIT skips this method.
- `unsigned_bits` sorts nonnegative IEEE floating-point values by their
  unsigned bit patterns. Negative zero uses the general path.
- `numpy.argsort` sorts the distance values directly.

All four methods use the actual distances to identify ties. The order of
pairs within an exact tie can affect the final rounding of Non-Metric Stress.

## Pair distances

When Pearson correlation or Stress needs all Euclidean pair distances,
NumPy can build the shared `condensed_pairs` vector using the same exact
integer dot products as the temporary vector for pair ordering. The
vector contains only pairs with i < j, in SciPy's `pdist` order. The
runner writes the square roots directly into that order. Other measures
can reuse the vector, including Spearman and Non-Metric Stress.

Check `details["distance_method"]` on each `condensed_pairs` resource.
The `integer_grid` path needs at least 1,024 points and 16 dimensions
with contiguous binary64 integer coordinates in the exact range.
The provider uses the scratch space already reserved for pair reductions.
It fits one squared norm per point and a block of 32 to 128 rows into
that space. The resource reports `block_rows` and `working_bytes`.
If the input or budget does not qualify, NumPy uses SciPy's `pdist`
for Euclidean pairs. Streaming and external ordering keep their own
block and disk budgets.

For large vectors, NumPy can check the index range once before gathering
projected distances. With JIT enabled and at least 524,288 binary64
distances, Spearman can carry each original midrank along when sorting
the projected lengths. The same permutation of both vectors preserves
the correlation. Each group of exactly equal projected lengths receives
its average rank in a private copy. Non-Metric Stress still sees the
projected lengths in original-distance order.

Compiled loops can accumulate the three Spearman products from doubled,
centered midranks. Each subtotal fits in a signed 64-bit integer. Python integers combine
the subtotals before normalization. Non-Metric Stress can sort long
runs of tied original distances with NumPy for the primary tie policy.
It rescales binary64 lengths with a single power-of-two factor when
that factor is normal and uses exponent scaling otherwise. Numba can
cache compiled functions between processes. The first call with an
empty cache can take longer than subsequent calls.

## Class pairs and regional geometry

Label T&C computes each class centroid once per space for up to 128
classes. Each point still competes against each rival separately. A
conservative error bound selects close comparisons for exact rational
arithmetic. With many uncertain comparisons or more classes, the metric
can use the original two-class interval calculation.

A ZADU instance can reuse original Label T&C scores across projections
for both DSC and CH-A. It keeps only the last successful ordered class
assignment per option combination. Changes in class membership or
sorted class order invalidate reuse. The cache is disabled for explicit
memory budgets, more than 128 classes, or label encodings above 1 MiB.
Direct measure calls keep no cache. For a single projection, inspect
`last_run_info["metrics"][i]["l_tnc"]["original_pairs"]` for `built`,
`reused` or `uncached`. This small label-dependent cache is separate
from the planned distance and neighbor resources.

[Gap Index](../measures/gap-index.md#how-triangles-are-matched) matches
the directed edges of a proposed 2D triangulation and checks its boundary
and orientation. It reuses the orientation determinants as projected areas.
A binary64 error bound can certify that the opposite vertex lies strictly
outside the circumcircle. Close calls, ties and extreme scales use exact
integer predicates. The coordinate-based diagonal rule stays the same.

For Euclidean and cityblock distances, small integral coordinates can use
64-bit arithmetic for the entire squared-area calculation. Floating-point
coordinates can use a common power-of-two unit and three signed digits per
coordinate. ZADU sums digit products in batches only when the dimension
and digit width guarantee that every sum fits in a signed 64-bit integer.
It then combines the terms using arbitrary-precision integers. Other blocks
use arbitrary-precision arithmetic throughout. All paths share the same
integer square root and normalization.
