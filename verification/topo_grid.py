"""Planar grids for the Topographic Product cancellation example."""


def grid(m, compact=False):
    if m < 2:
        raise ValueError("A grid needs at least two rows and columns")
    axis = [m * m * i + i * i for i in range(m)]
    scale = m if compact else m**3
    return {
        "original": [[u, scale * v] for u in axis for v in axis],
        "projection": [[scale * u, v] for u in axis for v in axis],
    }
