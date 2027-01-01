"""Plot the four directed empirical CDFs of the synthetic EDR matrix."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from indicator_study import study


def figure():
    cells = study()["EDR"].compute()
    edge = max(float(c.samples.max()) for c in cells.values()) * 1.05
    fg, muted = "#143347", "#48657a"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "udwave-indicator",
            "text.color": fg,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.labelcolor": fg,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.958, bottom=0.15, top=0.745, wspace=0.15, hspace=0.39)
    fig.text(0.045, 0.925, "One indicator, four distributions", fontsize=20, weight="bold")
    fig.text(
        0.046,
        0.869,
        "Synthetic EDR   /   rows: reference   /   columns: test   /   7 pulses averaged per measurement",
        fontsize=11,
        color=muted,
    )
    for ax, ((a, b), cell) in zip(axes.flat, cells.items()):
        color = "#00796d" if a == b else "#b25026"
        x = np.r_[0, cell.empirical.support, edge]
        y = cell.empirical.cdf(x)
        ax.fill_between(x, 0, y, step="post", color=color, alpha=0.09)
        ax.step(x, y, where="post", color=color, lw=2)
        ax.scatter(cell.samples, np.zeros_like(cell.samples) - 0.045, marker="|", color=color, s=24)
        ax.text(
            0, 1.08, f"D[{a}, {b}]", color=color, weight="bold", transform=ax.transAxes, fontsize=12
        )
        ax.text(
            1,
            1.08,
            f"{len(cell.samples)} pairs    /    median {cell.empirical.ppf(0.5):.3f}",
            ha="right",
            color=muted,
            transform=ax.transAxes,
        )
        ax.set(xlim=(0, edge), ylim=(-0.1, 1.06), yticks=[0, 0.5, 1])
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", lw=0.6, color="#cddcde")
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(
        0.03, 0.455, "Cumulative probability", rotation=90, ha="center", va="center", fontsize=11
    )
    fig.text(0.53, 0.061, "EDR difference", ha="center", fontsize=11)
    fig.text(
        0.53,
        0.02,
        "Self-comparisons include identical measurements. Pair counts share records.",
        ha="center",
        color=muted,
    )
    return fig


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "docs/distribution-matrix.svg"
    figure().savefig(target, metadata={"Date": None})
    lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
