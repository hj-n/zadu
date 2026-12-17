"""Use the Topographic Product grid and divide projected coordinates by m³."""

from .topo_grid import grid


def compressed_grid(m):
    if m < 3:
        raise ValueError("Procrustes needs at least two neighbors")
    data = grid(m)
    data["projection"] = [[x / m**3, y / m**3] for x, y in data["projection"]]
    return data
