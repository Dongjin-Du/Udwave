"""Draw the actual results of the binary example."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from indicator_choice import decision


def figure():
    ink, muted, blue, orange = "#143347", "#48657a", "#007c71", "#be4e1c"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "decipath",
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.labelcolor": ink,
        }
    )
    x = np.arange(1, 9)
    results = [decision(int(k)).results for k in x]
    fig = plt.figure(figsize=(10.8, 5.25))
    ax = fig.add_axes([0.105, 0.20, 0.68, 0.55])
    fig.text(0.045, 0.89, "When does the preferred indicator change?", fontsize=20, weight="bold")
    fig.text(
        0.046,
        0.807,
        "Synthetic screening example   /   false alarm weight fixed at 2   /   lower risk is better",
        fontsize=11,
        color=muted,
    )
    ax.set(xlim=(0.9, 8.1), ylim=(0, 1.75), xticks=x, yticks=[0, 0.2, 0.6, 1, 1.4, 1.6])
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe5e7", lw=0.65)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Missed detection weight", fontsize=11, labelpad=11)
    ax.set_ylabel("Weighted risk", fontsize=11, labelpad=12)
    ax.axvline(3, color=muted, ls=(0, (2, 4)), lw=1.1, zorder=1)
    for name, color, marker, note in [
        ("Precise", blue, "o", "20% missed"),
        ("Sensitive", orange, "s", "30% false alarms"),
    ]:
        risks = [r[name].risk for r in results]
        ax.plot(x, risks, marker=marker, c=color, lw=2.3, ms=6)
        ax.text(8.26, risks[-1] + 0.01, name, color=color, weight="bold", fontsize=12)
        ax.text(8.26, risks[-1] - 0.13, note, color=muted, fontsize=10)
    ax.scatter([3], [0.6], s=95, color=ink, edgecolor="white", zorder=5)
    ax.text(
        3,
        0.99,
        "Equal risk",
        ha="center",
        weight="bold",
        fontsize=11,
        bbox={"fc": "white", "ec": "none", "pad": 4},
    )
    ax.text(3, 0.84, "0.60", ha="center", color=muted, bbox={"fc": "white", "ec": "none", "pad": 2})
    return fig


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "docs/cost-sensitivity.svg"
    figure().savefig(target, metadata={"Date": None})
    lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
