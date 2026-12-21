"""Small independent pair-by-pair Label T&C training oracle."""

from itertools import combinations

import numpy as np
from scipy.special import expit


def scores(points, labels, tau):
    result = []
    for a, b in combinations(np.unique(labels), 2):
        u, v = points[labels == a], points[labels == b]
        y = np.concatenate((u, v))
        centers = np.stack((u.mean(axis=0), v.mean(axis=0)))
        radii = ((y - y.mean(axis=0)) ** 2).sum(axis=1)
        if tau is not None:
            distances = ((y[:, None] - centers) ** 2).sum(axis=2)
            margins = distances[:, 1] - distances[:, 0]
            margins[len(u) :] *= -1
            result.append(expit(margins / (tau * radii.mean())).mean())
        else:
            between = sum(
                len(group) * np.sum((group.mean(axis=0) - y.mean(axis=0)) ** 2)
                for group in (u, v)
            )
            r = between / (len(y) * radii.std())
            result.append(2 * expit((4.432010535838295 / 2) * r * np.exp(r)) - 1)
    return np.array(result)


def losses(x, y, labels, tau, author=False):
    delta = (scores(x, labels, tau) - scores(y, labels, tau)) * (2 if author else 1)
    t = np.maximum(delta, 0).mean()
    c = np.maximum(-delta, 0).mean()
    return np.array([t, c, (t + c) / 2])
