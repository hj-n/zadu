"""One-dimensional witnesses shared by the three Stress scores."""


def spike(n, moved, scale):
    if n < 2 or scale <= 0 or (moved and scale != 1):
        raise ValueError("Invalid Stress witness")
    return {
        "original": [[int(i == 0)] for i in range(n)],
        "projection": [[scale if i == int(moved) else 0] for i in range(n)],
    }
