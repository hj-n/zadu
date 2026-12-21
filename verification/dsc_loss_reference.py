"""Small independent DSC oracle with explicit rivals and a global scale."""

import numpy as np
from scipy.special import expit


def dense_loss(y, labels, temperature):
    centers = {label: y[labels == label].mean(axis=0) for label in np.unique(labels)}
    scale = np.mean(np.sum((y - y.mean(axis=0)) ** 2, axis=1))
    errors = []
    for point, label in zip(y, labels, strict=True):
        own = np.sum((point - centers[label]) ** 2)
        rival = min(
            np.sum((point - c) ** 2) for key, c in centers.items() if key != label
        )
        errors.append(expit((own - rival) / (temperature * scale)))
    return np.mean(errors)
