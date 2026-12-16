"""Deterministic, tie-free Euclidean realization of MRRE.Witness (n=30, k=20)."""


def witness():
    # The colors on edges within 0..28 are midpoints modulo 29 (2*15 = 1 mod 29).
    # At vertex a the missing midpoint is a itself. Give it to the edge to 29.
    n = 30
    ranks = [[0] * n for _ in range(n)]
    for a in range(29):
        for b in range(29):
            if a != b:
                ranks[a][b] = (a + b) * 15 % 29 + 1
        ranks[a][29] = ranks[29][a] = a + 1

    def coordinates(order):
        # A large diagonal makes squared distances increase with the edge ranks.
        return [
            [100000 * int(i == j) - rank for j, rank in enumerate(row)]
            for i, row in enumerate(order)
        ]

    # Selected positions 1..12 map to 29..18. Positions 13..29 map to 1..17.
    other = [0, *range(29, 17, -1), *range(1, 18)]
    x = coordinates([[other[r] for r in row] for row in ranks])
    return {"original": [[*row, 0] for row in x], "projection": coordinates(ranks)}
