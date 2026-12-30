"""Fig. 13: render latitude/longitude profiles and seven-period box plots."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.linewidth": .7})


def profile(path, directory, region):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for axis, vertical, direction in [("lat", True, "SN"), ("lon", False, "WE")]:
        ctr, mean, sd = np.array([[float(r[k]) for k in ("band_center_deg", "mean_SOC", "sd_SOC")]
                                 for r in rows if r["axis"] == axis]).T
        fig, ax = plt.subplots(figsize=(1.4, 5.2) if vertical else (6.0, 1.4))
        coords = (mean, ctr) if vertical else (ctr, mean)
        fill = ax.fill_betweenx if vertical else ax.fill_between
        fill(ctr, mean - sd, mean + sd, color="0.6", alpha=.30, lw=0)
        ax.plot(*coords, "-", color="0.25", lw=1.0, zorder=4)
        ax.scatter(*coords, c=mean, cmap="Spectral", norm=Normalize(9., 91.),
                   s=8, edgecolor="0.2", lw=.25, zorder=5)
        label = "SOC (MgC ha$^{-1}$)"
        ax.set_xlabel(label if vertical else "Longitude", fontsize=7)
        ax.set_ylabel("Latitude" if vertical else label, fontsize=7)
        coord_ax = ax.yaxis if vertical else ax.xaxis
        coord_ax.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-6 else f"{abs(x):g}°{direction[1 if x >= 0 else 0]}"))
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(directory / f"{region}_{axis}_line.png", dpi=300, transparent=True)
        plt.close(fig)


def boxes(directory, cn, us):
    d = [np.loadtxt(path, delimiter=",", encoding="utf-8-sig") for path in (us, cn)]
    if any(z.shape != (7, 6) for z in d):
        raise ValueError("Each box CSV must contain seven rows and six columns.")
    lim = (max(0, min(z[:, 0].min() for z in d) - 4), max(z[:, 4].max() for z in d) + 4)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, data, region, color in zip(axes, d, ("NA", "NEC"), ("#E08A3C", "#2C7C77")):
        stats = [dict(whislo=row[0], q1=row[1], med=row[2], q3=row[3], whishi=row[4], fliers=[],
                      label=str(1990 + 5 * i)) for i, row in enumerate(data)]
        ax.bxp(stats, showfliers=False, patch_artist=True, widths=.6,
               medianprops=dict(color="black", lw=1.1),
               boxprops=dict(facecolor=color, edgecolor="black", lw=.7, alpha=.85),
               whiskerprops=dict(color="0.35", lw=.7), capprops=dict(color="0.35", lw=.7))
        ax.plot(range(1, 8), data[:, 5], "-", color="black", lw=1.0,
                marker="o", ms=4, mfc="white", mec="black", zorder=6)
        ax.set_title(region, fontsize=10)
        ax.set_ylim(*lim)
        ax.set_xlabel("Representative year", fontsize=8)
        ax.tick_params(labelsize=7, rotation=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("SOC stock (MgC ha$^{-1}$)", fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "box_style1_nature.png", dpi=300, transparent=True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for r in ("cn", "us"):
        p.add_argument(f"{r}_profile", type=Path, help="CSV: axis (lat/lon), band_center_deg, mean_SOC, sd_SOC")
        p.add_argument(f"{r}_boxes", type=Path, help="Headerless CSV: seven rows of P5, P25, median, P75, P95, mean in period order")
    p.add_argument("output_directory", type=Path)
    a = p.parse_args()
    a.output_directory.mkdir(parents=True, exist_ok=True)
    profile(a.cn_profile, a.output_directory, "CN")
    profile(a.us_profile, a.output_directory, "US")
    boxes(a.output_directory, a.cn_boxes, a.us_boxes)


if __name__ == "__main__":
    main()
