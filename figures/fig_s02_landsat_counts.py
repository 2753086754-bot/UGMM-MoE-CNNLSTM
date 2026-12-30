"""Fig. S2: annual Landsat scene counts (1984–2020)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with year,total,total_OLI")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted((int(float(row["year"])), int(row["total"]), int(row["total_OLI"]))
                      for row in csv.DictReader(stream) if 1984 <= float(row["year"]) <= 2020)
    if [row[0] for row in rows] != list(range(1984, 2021)):
        parser.error("expected one record per year from 1984 through 2020")
    yr, tot, oli = np.asarray(rows).T
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.unicode_minus": False})

    # TM/OLI 分界: 第一个有 OLI 影像的年份
    oli_years = yr[oli > 0]
    split = (oli_years.min() - 0.5) if oli_years.size > 0 else yr.max() + 1
    ymax  = tot.max() * 1.18

    # 公共坐标轴设置
    def setup(ax):
        ax.axvline(split, color="black", linestyle="--", linewidth=1.3, zorder=4)
        ax.text((yr.min()+split)/2, ymax*0.93, "Landsat TM",  ha="center", va="top", fontsize=15, fontweight="bold")
        ax.text((split+yr.max())/2, ymax*0.93, "Landsat OLI", ha="center", va="top", fontsize=15, fontweight="bold")
        ax.set_xlabel("Year", fontsize=13)
        ax.set_ylabel("The number of Landsat TM/OLI", fontsize=13)
        ax.set_xlim(yr.min()-1, yr.max()+1)
        ax.set_ylim(0, ymax)
        ax.set_xticks(np.r_[1984, np.arange(1990, 2021, 5)])   # 1984 and every 5 years through 2020
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", linestyle="--", color="gray", alpha=0.6, zorder=0)
        ax.set_axisbelow(True)

    # ===== 样式 A: 经典灰交叉斜纹 =====
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(yr, tot, width=0.7, facecolor="#C9C9C9", edgecolor="black",
           hatch="xxx", linewidth=0.8, zorder=3)      # 斜纹: "xx"更疏 / "+++"网格 / ""无斜纹
    setup(ax)
    plt.tight_layout()
    plt.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
