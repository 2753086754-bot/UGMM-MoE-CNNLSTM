"""Fig. 14: plot the SOC-change area proportions for one region."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", choices=["CN", "US"])
    p.add_argument("input", type=Path, help="JSON: loss_pct, gain_pct, bin_pct (7 values), mean_change; use the seven-period common mask.")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    d = json.loads(a.input.read_text(encoding="utf-8-sig"))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif"],
                         "mathtext.fontset": "stix", "axes.linewidth": .8})
    fig, ax = plt.subplots(figsize=(3.9, 2.7))
    x = np.arange(7)
    colors = ["#B2182B", "#EF8A62", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#67A9CF", "#2166AC"]
    bars = ax.bar(x, d["bin_pct"], width=.82, color=colors, edgecolor="0.3", lw=.5)
    bars[3].set_edgecolor("0.5")
    ax.axvspan(-.5, 2.5, color=colors[0], alpha=.045, lw=0)
    ax.axvspan(3.5, 6.5, color=colors[-1], alpha=.045, lw=0)
    ax.set_xticks(x, ["< -10", "-10~-5", "-5~-2", "-2~+2", "+2~+5", "+5~+10", "> +10"],
                  rotation=40, ha="right", fontsize=7.5)
    ax.set_ylim(0, 40)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.tick_params(labelsize=7.5)
    ax.set_ylabel("Area proportion (%)", fontsize=9)
    ax.set_xlabel("ΔSOC class (Mg C ha$^{-1}$)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(.5, 38, "Loss", ha="center", fontsize=7.5, color=colors[0], style="italic")
    ax.text(5.2, 38, "Gain", ha="center", fontsize=7.5, color=colors[-1], style="italic")
    ax.text(.97, .97, f"Loss {round(d['loss_pct'])}%\nGain {round(d['gain_pct'])}%\nMean {d['mean_change']:+.1f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=.5, alpha=.92))
    name, color = {"CN": ("NEC (China)", "#2C7C77"), "US": ("NA (USA)", "#E08A3C")}[a.region]
    ax.set_title(name, fontsize=10, color=color, pad=6)
    fig.tight_layout()
    fig.savefig(a.output, dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
