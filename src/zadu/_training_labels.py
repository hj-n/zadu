"""One fixed-label partition per training runner, independent of coordinates."""

import numpy as np

from .measures.utils.validation import validate_labels


def partition(label, n, minimum, runner=None):
    labels = np.asarray(label)
    key = None
    if (
        runner is not None
        and labels.shape == (n,)
        and labels.dtype.kind in "biufSU"
        and labels.itemsize <= 64
    ):
        # Keep a snapshot, not an array identity. A view, NumPy array or
        # CPU tensor can be mutated between any two calls. Object bytes
        # identify pointers rather than values and cannot be used here.
        key = labels.dtype, labels.tobytes(), minimum
        cached = getattr(runner, "_training_labels", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        labels = np.frombuffer(key[1], dtype=labels.dtype)
    labels = validate_labels(labels, n, min_classes=minimum)
    names, first, ids, counts = np.unique(
        labels, return_index=True, return_inverse=True, return_counts=True
    )
    data = names, first, ids.reshape(-1), counts
    if key is not None:
        runner._training_labels = key, data
    return data
