# Train with PyTorch

Use `optimize()` to move the points in an existing embedding. Use
`loss()` to train a model that can project new observations. In both
cases, call `measure()` on the resulting coordinates to see how the
original scores changed.

[Install the development version with PyTorch](../getting-started/installation.md#training-with-pytorch).
These experimental methods support [20 of the 22 measures](../measures/index.md#experimental-training-api).
Each training runner takes **one specification** and **all observations
in the original row order**. An evaluation runner can check several
measures at once.

## Refine an embedding

Start from the [Swiss roll comparison](comparing-embeddings.md). For
each point, compare its 15 nearest neighbors in 3D and 2D.
**Trustworthiness** penalizes distant points that enter the neighborhood
in 2D. **Continuity** penalizes original neighbors that move too far away.

![The same 800 observations in PCA, after optimizing both directions, and after optimizing continuity alone. The middle layout separates the blue and orange bands more distinctly.](../assets/training-swiss-roll.png)

Color tracks position along the roll. Both runs start from the same
PCA coordinates. The first minimizes the mean of the two smoothed
penalties. The second focuses on keeping original neighbors together.

```python
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from zadu import ZADU, make_spec

X, position = make_swiss_roll(n_samples=800, random_state=42)
pca = PCA(n_components=2).fit_transform(X)

tnc = make_spec("tnc", k=15)
trainer = ZADU([tnc], X)
both, history = trainer.optimize(
    init=pca, objective="mean", steps=200, lr=0.1, return_history=True
)
keep = trainer.optimize(init=pca, objective="continuity", steps=200, lr=0.1)
```

Check both directions and a third property, preservation of straight-line
distances. Run this block after the one above.

```python
check = ZADU([tnc, make_spec("sn_stress")], X)
for name, layout in [("PCA", pca), ("Both", both), ("Continuity", keep)]:
    scores, stress = check.measure(layout)
    print(name, round(scores["trustworthiness"], 3),
          round(scores["continuity"], 3),
          round(stress["scale_normalized_stress"], 3))
```

| Layout | Trustworthiness ↑ | Continuity ↑ | Scale-normalized stress ↓ |
| --- | ---: | ---: | ---: |
| PCA | 0.933 | 0.990 | **0.239** |
| Optimize both | **0.997** | 0.988 | 0.291 |
| Optimize continuity | 0.983 | **0.997** | 0.314 |

For this example, the middle layout incurs the smallest penalty for
false neighbors. The right layout incurs the smallest penalty for
missing neighbors. PCA preserves overall distances best. Choose the
layout according to the comparisons a reader will make.

### Read the training history

```python
for key, values in history.items():
    print(key, len(values), round(values[0], 4), round(values[-1], 4))
```

| Series | Entries | Start | End |
| --- | ---: | ---: | ---: |
| `loss` | 201 | 0.0500 | 0.0153 |
| `soft_trustworthiness` | 201 | 0.9123 | 0.9827 |
| `soft_continuity` | 201 | 0.9877 | 0.9867 |

The initial coordinates occupy index zero. Each Adam update adds one
entry. Here `loss` equals one minus the mean of the two soft scores.
[Soft neighborhood membership](../measures/trustworthiness-continuity.md#what-the-loss-computes)
lets gradients move points near the boundary. The original scores use
discrete neighbor sets. Even when the loss falls, one or both evaluation
scores can fall too.

For a single T&C direction, history contains only its soft score and
the loss. Most measures return the final coordinates. [Gap Index](../measures/gap-index.md)
returns the earliest coordinates with the lowest exact `gap_index`.
For that measure, use `np.argmin(history["gap_index"])` to find the
returned step.

## Train an encoder

This independent example uses a small neural network to map three
features to two coordinates. The objective is squared
[scale-normalized stress](../measures/scale-normalized-stress.md).
The network sees the entire training set in each update. We reserve
100 observations to evaluate the learned mapping on new rows.

```python
import torch
from sklearn.datasets import make_swiss_roll
from zadu import ZADU, make_spec

torch.manual_seed(42)
X, _ = make_swiss_roll(n_samples=500, random_state=42)
train, test = X[:400], X[400:]
spec = make_spec("sn_stress")
trainer = ZADU([spec], train)
x = torch.tensor(train, dtype=torch.float64)
encoder = torch.nn.Sequential(
    torch.nn.Linear(3, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)
).double()
optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)

for step in range(100):
    optimizer.zero_grad()
    loss = trainer.loss(encoder(x))
    loss.backward()
    optimizer.step()

encoder.eval()
with torch.no_grad():
    projected = encoder(torch.tensor(test, dtype=x.dtype)).cpu().numpy()
print(ZADU([spec], test).measure(projected))
```

Keep the model output attached to the PyTorch graph until you have
called `backward()`. The scalar returned by `loss()` has the embedding
tensor's dtype and device. The final evaluation compares distances
**among the 100 test observations**. Construct a new runner for these
rows because the training runner holds the 400 original training rows.

## Use class labels

[Neighborhood Hit](../measures/neighborhood-hit.md) rewards neighbors
with matching labels. This separate example checks whether grouping
flowers by species also preserves the original neighbors.

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from zadu import ZADU, make_spec

X, labels = load_iris(return_X_y=True)
start = PCA(n_components=2).fit_transform(X)
nh = make_spec("nh", k=10)
end = ZADU([nh], X).optimize(init=start, label=labels, steps=100, lr=0.01)

check = ZADU([nh, make_spec("tnc", k=10)], X)
for layout in [start, end]:
    print(check.measure(layout, label=labels))
```

| Iris layout | Neighborhood Hit ↑ | Trustworthiness ↑ | Continuity ↑ |
| --- | ---: | ---: | ---: |
| PCA | 0.932 | 0.983 | 0.991 |
| Optimize NH | 1.000 | 0.955 | 0.957 |

Every flower now has ten neighbors of its own species, yet both T&C
scores fell. Points can exchange neighbors within a class without
changing NH. Since the optimizer used the species labels, this perfect
NH describes agreement on the training data alone.

## Choose settings

- Put `k`, `method` and other measure parameters in `make_spec()`.
  Pass `label`, `objective` and `temperature` to `loss()` or `optimize()`
  only where supported. The [training table](../measures/index.md#experimental-training-api)
  lists all choices, defaults and history keys.
- Use `init="pca"` for a two-dimensional start, `init="random"` with
  `random_state` for a repeatable random start, or pass coordinates
  directly. The optimizer copies the input and returns a NumPy array.
  For sampled CADI, set `random_seed` in the specification separately.
- Adam defaults to 200 steps at `lr=0.1` in coordinate units. If the
  loss oscillates, try a smaller learning rate with the same start.
  Lower temperatures sharpen soft neighbor transitions and can leave
  very small gradients. Compare the original scores after each run.
- Start with CPU float64. For supported two-dimensional runs,
  `optimize(device="mps")` uses float32. For CUDA, put the model and
  input on CUDA and use `loss()` in your own loop. See
  [training devices](../measures/index.md#training-devices) for limits.
- Full-batch objectives can require quadratic memory. A configured
  memory budget is unsupported. Subsampling changes the neighborhoods
  and pair distributions, so record the rows you used.

See the [runner API](../reference/zadu.md#training-methods) for signatures.
