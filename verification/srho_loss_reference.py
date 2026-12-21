"""Dense comparison oracle for tiny examples only."""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata


def dense_loss(x, y, temperature):
    target = rankdata(pdist(x), method="average")
    distances = pdist(y)
    z = distances / np.sqrt(np.mean(distances**2))
    differences = z[:, None] - z[None, :]
    wins = np.clip(0.5 + differences / (2 * temperature), 0.0, 1.0)
    ranks = 0.5 + wins.sum(axis=1)
    return 1.0 - np.corrcoef(target, ranks)[0, 1]
