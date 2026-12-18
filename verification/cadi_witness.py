"""A singleton anchor and one target class on a line."""


def line(m, split):
    if m < 2:
        raise ValueError("CADI needs two or more endpoints")
    cut = m // 2 if split else 0
    return {
        "original": [[i] for i in range(m + 1)],
        "projection": [[-i if i <= cut else i] for i in range(m + 1)],
        "labels": [0] + [1] * m,
    }
