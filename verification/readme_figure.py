"""Render the README comparison with python -m verification.readme_figure."""

from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap


def roll_style(position):
    colors = LinearSegmentedColormap.from_list(
        "roll",
        ["#52249a", "#3453ce", "#0683bc", "#019887", "#b3b634", "#f79518", "#cf3c30"],
    )
    return dict(c=position, cmap=colors, s=14, edgecolors="white", linewidths=0.28)


def main():
    x, position = make_swiss_roll(n_samples=800, random_state=42)
    pca = PCA(n_components=2).fit_transform(x)
    isomap = Isomap(n_neighbors=10, eigen_solver="dense").fit_transform(x)

    style = roll_style(position)
    fig = Figure(figsize=(12, 3.65), facecolor="white")
    ax = fig.add_axes([0, 0.045, 0.29, 0.81], projection="3d")
    # Outline the generating surface to show the folds in the 3D view.
    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 250)
    for height in (0, 21):
        ax.plot(
            t * np.cos(t),
            np.full_like(t, height),
            t * np.sin(t),
            color="#6e829d",
            lw=1,
            alpha=0.75,
        )
    for angle in np.linspace(t[0], t[-1], 17):
        ax.plot(
            [angle * np.cos(angle)] * 2,
            [0, 21],
            [angle * np.sin(angle)] * 2,
            color="#a8b7c8",
            lw=0.7,
            alpha=0.65,
        )
    ax.scatter(*x.T, **style, depthshade=False)
    ax.set_box_aspect(np.ptp(x, axis=0), zoom=1.23)
    ax.view_init(elev=13, azim=-70)
    ax.set_axis_off()
    for data, left, width in [(pca, 0.315, 0.22), (isomap, 0.57, 0.41)]:
        ax = fig.add_axes([left, 0.07, width, 0.75])
        ax.scatter(*data.T, **style)
        ax.set_aspect("equal")
        ax.margins(0.035)
        ax.set_axis_off()

    for center, title in [
        (0.145, "Swiss roll · 3D"),
        (0.425, "PCA · 2D"),
        (0.775, "Isomap · 2D"),
    ]:
        fig.text(
            center, 0.9, title, ha="center", color="#1f2c46", fontsize=15, weight="bold"
        )
    path = Path(__file__).resolve().parents[1] / "docs/assets/swiss-roll.png"
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
