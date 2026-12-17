"""Integer coordinates for the four-row Gap Index constructions."""


def kite(t, h, c):
    return [[0, 0], [t, h], [c, 0], [t, -h]]


def layout(*, slope=None, step=None, diagonal=None, reciprocal=None):
    if reciprocal is not None:
        if reciprocal < 2:
            raise ValueError("The smaller share must be at most one half")
        return dict(original=kite(1, 1, 1), projection=kite(2, 1, 2 * reciprocal))
    if slope < 1 or step < 2 or diagonal not in {"ac", "bd"}:
        raise ValueError("Invalid Gap Index flip")
    # Scaling by c avoids rounding the in-circle predicates. Widths c-2 and c
    # straddle the threshold c-1. In unit coordinates the displacement is 2/c.
    c = step * (1 + slope**2) + 1
    return dict(
        original=kite(c - step, c, c),
        projection=kite(step, slope * step, c - (2 if diagonal == "ac" else 0)),
    )
