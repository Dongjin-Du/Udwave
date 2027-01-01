"""Optional figure for inspecting installation-to-installation timing stability."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from packet_study import GROUP, US, calibration
from scipy.signal import hilbert


def figure():
    reference, plan = calibration()
    result = plan.apply(reference)
    sel = plan.groups[GROUP]
    winner = sel.selected
    runner = next(t for t in sel.candidates if t != winner)
    fg, teal, orange, muted = "#15364a", "#007b71", "#af4c20", "#4b6779"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "udwave",
            "font.size": 11,
            "text.color": fg,
            "xtick.color": muted,
            "ytick.color": fg,
            "axes.labelcolor": fg,
        }
    )
    fig, ax = plt.subplots(figsize=(11.2, 5.1))
    fig.subplots_adjust(left=0.125, right=0.95, bottom=0.17, top=0.72)
    fig.text(0.033, 0.90, "Selecting the repeatable packet", fontsize=20, weight="bold")
    fig.text(
        0.034,
        0.826,
        "Synthetic calibration   /   128 kHz   /   5 installations   /   7 pulses each",
        color=muted,
        fontsize=12,
    )
    center = winner.center_s / US
    half = sel.settings.width_s / (2 * US)
    ax.axvspan(center - half, center + half, color="#dcf4eb")
    ax.axvline(center, linewidth=1.15, ls="--", color=teal)
    for row in result.records:
        i = 4 - int(row.test_id)
        if row.key.pulse != 3:
            continue
        t = (row.trace.time_s - row.zero_s) / US
        use = (t >= 70) & (t <= 245)
        envelope = np.abs(hilbert(row.trace.received[use]))
        ax.plot(t[use], i + 0.39 * envelope, lw=1.6, color="#4f718a")
        for peak in row.peaks:
            ax.plot(
                peak.delay_s / US,
                i + 0.39 * peak.score,
                marker="o",
                color=teal if abs(peak.delay_s - winner.center_s) < half * US else orange,
                ms=6,
            )
    for track, color, desc in [(winner, teal, "Selected"), (runner, orange, "Stronger echo")]:
        label = f"{desc}   /   SD {track.std_s / US:.2f} µs"
        ax.text(
            track.center_s / US, 4.99, label, ha="center", color=color, weight="bold", fontsize=11
        )
    ax.set(
        yticks=np.arange(5) + 0.15,
        yticklabels=[f"Test {j}" for j in range(5, 0, -1)],
        xlim=(70, 245),
        ylim=(-0.28, 5.18),
        xticks=np.arange(80, 245, 20),
    )
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("Delay after crosstalk reference (µs)", labelpad=11)
    fig.text(
        0.50,
        0.022,
        "One pulse envelope per test shown. The shaded window stays fixed at 120 µs.",
        color=muted,
        fontsize=10,
        ha="center",
    )
    return fig


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "docs/packet-selection.svg"
    figure().savefig(target, metadata={"Date": None})
    lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
