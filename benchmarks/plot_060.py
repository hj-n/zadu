"""Rebuild the M4 comparison chart from the recorded timing ratios."""

import csv
from math import log2
from pathlib import Path

from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "docs/assets/benchmark-060-m4.csv").open(newline="") as stream:
        values = {
            (row["workload"], int(row["n"])): float(row["speedup_vs_base"])
            for row in csv.DictReader(stream)
            if row["backend"] == "numpy"
            and row["mode"] == "single"
            and row["speedup_vs_base"]
            and row["n"] in ("100", "1000", "3000")
            and row["workload"] not in ("neighbors", "pairs", "ordered", "mixed")
        }
    names = sorted((m for m, n in values if n == 3000), key=lambda m: -values[m, 3000])
    fig = Figure(figsize=(11, 7.8), facecolor="white")
    ink = "#172b43"
    fig.text(0.02, 0.942, "CPU speed by measure", color=ink, weight="bold", size=17)
    fig.text(
        0.02,
        0.902,
        "Apple M4   /   0.5.4 time ÷ 0.6.0 candidate time   /   Matched settings",
        color="#435870",
        size=11,
    )
    for i, n in enumerate([100, 1000, 3000]):
        ax = fig.add_axes([0.11 + i * 0.302, 0.054, 0.273, 0.768])
        ax.set_title(f"{n:,} rows", size=12, color=ink, weight="bold", pad=9)
        ax.set_xlim(-5.65, 5.65)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_yticks(
            range(len(names)),
            labels=names if i == 0 else [""] * len(names),
            fontfamily="DejaVu Sans Mono",
            color=ink,
        )
        ax.set_xticks(
            [-4, -2, 0, 2, 4],
            ["1/16\u00d7", "1/4\u00d7", "1\u00d7", "4\u00d7", "16\u00d7"],
            color="#435870",
        )
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for j in range(0, len(names), 2):
            ax.axhspan(j - 0.5, j + 0.5, facecolor="#f4f7fa")
        ax.axvline(0, color="#9baabb", lw=1)
        for j, name in enumerate(names):
            ratio = values[name, n]
            x = log2(ratio)
            color = "#006c68" if x >= 0 else "#ad431e"
            ax.plot([0, x], [j, j], lw=3, color=color, solid_capstyle="round")
            ax.plot(x, j, "o", ms=5, color=color)
            ax.text(
                x + (0.27 if x >= 0 else -0.27),
                j,
                f"{ratio:.2f}\u00d7",
                color=color,
                ha="left" if x >= 0 else "right",
                va="center",
                size=9,
            )
    fig.savefig(ROOT / "docs/assets/benchmark-060-m4.png", dpi=160)


if __name__ == "__main__":
    main()
