# Pearson correlation of pair distances

## P2. Correlation approaching one with zero nearest-neighbor overlap

For every ε > 0, there are six aligned observations whose pairwise
distance correlation satisfies 1 − ε < r < 1 and whose six unique
nearest neighbors all change. The number of rows stays fixed as ε
decreases. The proof uses real coordinates on a line.

### Coordinates and row identities

[Geometry.lean](Geometry.lean) uses two triples with separation
parameter L > 5. Columns below identify observations, so the two
layouts must be read in the same column order.

| Row ID | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input X | 0 | 1 | 3 | L | L + 1 | L + 3 |
| Projection Y | 0 | 3 | 1 | L | L + 3 | L + 1 |
| Nearest row in X | 1 | 0 | 1 | 4 | 3 | 4 |
| Nearest row in Y | 2 | 2 | 0 | 5 | 5 | 3 |

Each row has a neighbor within its triple at distance at most 2.
Every cross-triple distance is at least L − 3 > 2. Lean checks strict
comparisons against every other eligible row. Thus every nearest row
is unique, and the two maps disagree on all six IDs. At L = 5 the
boundary rows can have ties.

### Formula and quantifiers

`upper_triangle` proves the enumeration contains each pair i < j
exactly once. `pair_lengths` evaluates all 15 absolute differences in
each layout. [Correlation.lean](Correlation.lean) subtracts each vector's
mean and evaluates the centered products. Both means are (9L + 12)/15.
For the two centered vectors a and b,

```text
S = a · a = b · b = (18(L − 2)² + 160)/5 > 0
a · b = S − 32
r = (S − 32)/S = 1 − 80/(9(L − 2)² + 80).
```

The gap between the squared norm and the cross product stays fixed
while the squared norm grows. For every ε > 0, `near_one` takes
B = max(5, 80/ε). Every L > B satisfies 9(L − 2)² + 80 > L > 80/ε.
This sufficient threshold gives 1 − ε < r < 1 together with zero
overlap. Overlap counts the fraction of unchanged nearest row IDs.
It uses no class labels.

### Reproduce

After [Lean setup](../README.md#reproduce), run from the checkout root

```sh
python -m verification.lean_pr
python -m pytest -q verification/test_pr.py
```

[Audit.lean](Audit.lean) reports dependencies of ten declarations.
[Check.lean](Check.lean) exports exact squared lengths and all nearest
row IDs. For the three gap fixtures it also checks the coordinates
against the definitions of X and Y and exports the proved neighbor maps.

The [Python checker](../../lean_pr.py) reconstructs the geometry and
uses integer square roots with outward rounding to bound the actual
lengths, centered products and correlation. For L = 10, 100 and 1000
the intervals collapse to the exact rational values from the formula.
The [recorded evidence](evidence.json) covers 11 inputs. A grid spacing
of 10⁻⁹⁰ resolves the nearly equal lengths in the scaled simplex. The
[API comparisons](../../results/pr.json) exercise both NumPy entry
points. The theorem concerns exact arithmetic, while these comparisons
measure floating-point error on the selected inputs.
