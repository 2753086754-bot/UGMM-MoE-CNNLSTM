"""Fig. S27(m–p): seven-period SOC trajectories for four windows."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from matplotlib.lines import Line2D

YEARS = np.array([1987, 1993, 1998, 2003, 2008, 2013, 2018], dtype=float)
EDGES = [(1984, 1990), (1991, 1995), (1996, 2000), (2001, 2005), (2006, 2010), (2011, 2015), (2016, 2020)]


def fmt_m(val: float, spec: str = "+.1f") -> str:
    return format(val, spec).replace("-", "\u2212")


def load_data(csv_path):
    by_p = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p = row["panel"]
            by_p.setdefault(p, {"panel": p, "label": row["label"], "v": [], "sd": [],
                                "delta": float(row["delta_7p"]), "slope": float(row["slope_decade"])})
            by_p[p]["v"].append(float(row["mean_SOC"]))
            by_p[p]["sd"].append(float(row["mean_fold_SD"]))
    order = ["(m)", "(n)", "(o)", "(p)"]
    res = []
    for k in order:
        d = by_p[k]
        d["v"] = np.array(d["v"], float)
        d["sd"] = np.array(d["sd"], float)
        coef = np.polyfit(YEARS, d["v"], 1)
        d["fit"] = np.polyval(coef, YEARS)
        d["is_low"] = k in ("(m)", "(o)")
        res.append(d)
    return res


def reset_rc(font="Times New Roman"):
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": font,
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#000000",
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def set_common_ylims(ax, is_low: bool):
    if is_low:
        ax.set_ylim(9, 41)
        ax.set_yticks([10, 20, 30, 40])
        return 29.0
    else:
        ax.set_ylim(42, 88)
        ax.set_yticks([45, 60, 75, 85])
        return 61.0


def stat_text(d):
    return f"ΔSOC = {fmt_m(d['delta'])}\nSlope = {fmt_m(d['slope'])} dec⁻¹"


def place_stat(ax, j, d, fontsize=6.9, color="#111111"):
    txt = stat_text(d)
    if j in (0, 1):
        ax.text(0.04, 0.06, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=fontsize, color=color, linespacing=1.2)
    elif j == 2:
        ax.text(0.96, 0.94, txt, transform=ax.transAxes, ha="right", va="top", fontsize=fontsize, color=color, linespacing=1.2)
    else:
        ax.text(0.96, 0.06, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=fontsize, color=color, linespacing=1.2)


def style02(data):
    reset_rc("Times New Roman")
    plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    cols = ["#A50F15", "#D95F0E", "#333333", "#006D2C"]
    markers = ["o", "s", "D", "^"]
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.25), dpi=300)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.85, bottom=0.28, wspace=0.23)
    for j, (ax, d) in enumerate(zip(axs, data)):
        lc = cols[j]
        thr = set_common_ylims(ax, d["is_low"])
        ax.set_xlim(1984, 2021); ax.set_xticks([1987, 1998, 2008, 2018])
        ax.axhline(thr, color="#999999", lw=0.7, ls=":")
        ax.plot(YEARS, d["fit"], ls="--", color=lc, lw=0.9, alpha=0.55)
        ax.errorbar(YEARS, d["v"], yerr=d["sd"], fmt=markers[j] + "-", color=lc, lw=1.35, ms=4.0,
                    mfc=lc, mec="white", mew=0.6, ecolor=lc, elinewidth=0.85, capsize=2.2, capthick=0.8)
        ax.set_title(f"{d['panel']} {d['label']}", loc="left", pad=5, fontsize=8.0, fontweight="bold")
        place_stat(ax, j, d, fontsize=6.7)
        if j == 0: ax.set_ylabel("SOC stock (Mg C ha⁻¹)", fontsize=8.3, fontweight="bold")
    fig.text(0.528, 0.135, "Mapping period midpoint (year)", ha="center", va="center", fontsize=8.2)
    handles = [
        Line2D([0], [0], color="#333", lw=1.35, marker="o", ms=4.0, label="Core mean ± inter-fold SD"),
        Line2D([0], [0], color="#333", lw=0.9, ls="--", alpha=0.6, label="Linear OLS trend"),
        Line2D([0], [0], color="#999", lw=0.7, ls=":", label="29 / 61 Mg C ha⁻¹ threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.528, 0.005), ncol=3, frameon=False, fontsize=7.2)
    return fig



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV of seven ordered rows per panel: panel,label,mean_SOC,mean_fold_SD,delta_7p,slope_decade")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig = style02(load_data(args.input))
    fig.savefig(args.output, dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
