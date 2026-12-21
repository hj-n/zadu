"""Reproduce the training guide figure with python -m verification.training_figure."""

from pathlib import Path

from matplotlib.figure import Figure
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA

from zadu import ZADU, make_spec

from .readme_figure import roll_style


def main():
    x, position = make_swiss_roll(n_samples=800, random_state=42)
    pca = PCA(n_components=2).fit_transform(x)
    tnc = make_spec("tnc", k=15)
    trainer = ZADU([tnc], x)
    check = ZADU([tnc, make_spec("sn_stress")], x)
    layouts = [
        pca,
        trainer.optimize(init=pca, objective="mean", steps=200, lr=0.1),
        trainer.optimize(init=pca, objective="continuity", steps=200, lr=0.1),
    ]
    titles = ["PCA", "Optimize both", "Optimize continuity"]
    style = roll_style(position)
    fig = Figure(figsize=(12, 4.5), facecolor="white")
    for i, (title, layout) in enumerate(zip(titles, layouts, strict=True)):
        scores, stress = check.measure(layout)
        t, c = scores["trustworthiness"], scores["continuity"]
        s = stress["scale_normalized_stress"]
        print(f"{title} | {t:.3f} | {c:.3f} | {s:.3f}")
        center = (i + 0.5) / 3
        ax = fig.add_axes([center - 0.15, 0.14, 0.30, 0.72])
        ax.scatter(*layout.T, **style)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.text(
            center,
            0.90,
            title,
            ha="center",
            color="#1f2c46",
            fontsize=15,
            weight="bold",
        )
        fig.text(
            center,
            0.065,
            f"T  {t:.3f}     C  {c:.3f}",
            ha="center",
            color="#304461",
            fontsize=13,
        )
    path = Path(__file__).resolve().parents[1] / "docs/assets/training-swiss-roll.png"
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
