# ZADU API

Construct a runner for one original dataset, then call a measurement method.
The [quickstart](../getting-started/quickstart.md) includes a complete example.

## Constructor arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `spec_list` | required | Ordered dictionaries containing `id` and optional `params` |
| `orig` | required | Finite numeric array `(n, d)`; copied into a read-only snapshot |
| `return_local` | `False` | Return separate per-point scores where supported |
| `verbose` | `False` | Print the name of each measure as it runs |
| `geodesic` | `False` | Use spherical angular distances for shared original-space resources; see [scope](../guides/evaluating-projections.md#spherical-coordinates) |
| `max_memory_bytes` | `None` | Byte-count alternative to `execution.memory_budget`; conflicting limits raise `ValueError` |
| `execution` | default `ExecutionConfig` | Backend, memory, and collection settings |

## Reusing a runner or its specifications

Use `ZADU(runner.spec_list, new_orig)` to evaluate a different dataset.
The list uses full metric IDs and preserves the parameters you supplied.
For example, omitting SnC's `k` lets the new runner choose a neighborhood
size from the new row count. An explicit `k=8` stays fixed. Editing the
list leaves the current runner's execution plan unchanged. After a single
measurement, inspect `runner.last_run_info["metrics"][i]["effective_params"]`
for the values used by request `i`.

A NumPy runner can be copied with `copy.deepcopy` or passed to a worker
process using Python's `pickle` protocol when its inputs are serializable.
The copy includes the original data, cached resources and current state of
any supplied random generators. For large caches, consider constructing
one runner per worker from the specifications and original data.
Use the same ZADU version in each process.

## Return values

| Call | Default result | With `return_local=True` |
| --- | --- | --- |
| `measure(emb, label=None)` | List of score dictionaries, one per specification | `(global_scores, local_scores)` |
| `measure_many(embeddings, labels=None)` | List of measurement results, one per projection | List of the tuples above |
| `iter_measure_many(embeddings, labels=None)` | Iterator of `EmbeddingResult` objects | Each object's `result` is the tuple above |

The singular call uses **`label`**; collection methods use **`labels`**.
`local_scores` contains a dictionary of arrays for supported measures and
`None` otherwise. Arrays have one entry per sample in input row order.

An `EmbeddingResult` has `index`, `result`, and `run_info` attributes.
`runner.last_run_info` is `None` before a completed call and is reset when a new
evaluation begins. For a stream it is finalized on exhaustion or explicit
closure; [stream diagnostics](../guides/many-projections.md) are aggregate-only.

## Training methods

[Install PyTorch support for training](../getting-started/installation.md#training-with-pytorch)
and construct a runner with one supported specification. Both methods
take the full set of rows. Set measure parameters such as `k` in
`make_spec()`. Pass training options directly to the method.

| Call | Result |
| --- | --- |
| `loss(emb, ...)` | Scalar PyTorch tensor on the input tensor's device, with its dtype |
| `optimize(init=..., ...)` | NumPy array of coordinates |
| `optimize(..., return_history=True)` | Pair of coordinates and a dictionary of lists, including step zero |

See [training examples](../guides/training.md) and the
[objective, label and history key table](../measures/index.md#experimental-training-api).
A runner with multiple specifications, an evaluation-only measure or
a configured memory budget raises `NotImplementedError` on training calls.

## Checking a planned calculation

For a single projection, inspect `runner.last_run_info["metrics"]`. Each item
records the request index, the supplied parameter names, and the effective
metric arguments. Two requests for the same measure have distinct indices.
The report represents generators, callables and arrays by their type names.
A resource lists the indices of its consumers under `consumer_indices`.

NumPy shares compatible neighbor tables across requests. Each measure
receives only its requested prefix. An explicitly supplied neighborhood must
exclude the query row and contain distinct in-range integer row IDs. Neighborhood
Hit also checks the table against the Euclidean order of the projection.
Explicit rank matrices must agree with their neighbor IDs and rank each query
row at zero.

## Exceptions

- Invalid shapes, values, parameters, or labels raise `ValueError` or `TypeError`.
- A required planned allocation exceeding the budget raises `MemoryError`.
- A calculation failure in a collection is wrapped in `EmbeddingExecutionError`;
  `embedding_index` identifies the input and `__cause__` preserves the error.
  Pre-execution input validation and input-iterator errors are not wrapped.

Keep rows aligned across inputs. Do not overlap calls on a single runner.

## Signatures

::: zadu.ZADU
    options:
      members:
        - measure
        - measure_many
        - iter_measure_many
        - loss
        - optimize
      show_root_full_path: false
