"""Fig. 8: compare partition-level held-out R² and RMSE from prepared metrics."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = 6
NAME_BASELINE = "baseline"
NAME_MODEL = "UGMM-MoE-CNNLSTM"
SOC_UNIT = "MgC ha$^{-1}$"
COLOR_BASELINE, COLOR_MODEL = "#4472C4", "#C0504D"

def plot_comparison(r2_base, rmse_base, r2_model, rmse_model, n_list, output):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(K)
    width = 0.38

    # --- 左: R² ---
    ax = axes[0]
    bars1 = ax.bar(x - width/2, r2_base, width, color=COLOR_BASELINE,
                   edgecolor='black', linewidth=0.6, label=NAME_BASELINE)
    bars2 = ax.bar(x + width/2, r2_model, width, color=COLOR_MODEL,
                   edgecolor='black', linewidth=0.6, label=NAME_MODEL)

    # 数值标签
    for bar, v in zip(bars1, r2_base):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for bar, v in zip(bars2, r2_model):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"P{k+1}\nn={n_list[k]}" for k in range(K)],
                       fontsize=9)
    ax.set_ylabel('Test R²', fontsize=11)
    ax.set_title('(a) R² by partition', fontsize=12)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, max(max(r2_base), max(r2_model)) * 1.15)

    # --- 右: RMSE ---
    ax = axes[1]
    bars1 = ax.bar(x - width/2, rmse_base, width, color=COLOR_BASELINE,
                   edgecolor='black', linewidth=0.6, label=NAME_BASELINE)
    bars2 = ax.bar(x + width/2, rmse_model, width, color=COLOR_MODEL,
                   edgecolor='black', linewidth=0.6, label=NAME_MODEL)

    for bar, v in zip(bars1, rmse_base):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.15,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8)
    for bar, v in zip(bars2, rmse_model):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.15,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"P{k+1}\nn={n_list[k]}" for k in range(K)],
                       fontsize=9)
    ax.set_ylabel(f'Test RMSE ({SOC_UNIT})', fontsize=11)
    ax.set_title('(b) RMSE by partition', fontsize=12)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')

    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="CSV: six rows P1–P6 in order, with r2_baseline,rmse_baseline,r2_ugmm,rmse_ugmm,n")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != K:
        p.error("expected one row per partition (six rows)")
    metrics = [[float(r[key]) for r in rows] for key in ("r2_baseline", "rmse_baseline", "r2_ugmm", "rmse_ugmm")]
    plot_comparison(*metrics, [int(r["n"]) for r in rows], a.output)
