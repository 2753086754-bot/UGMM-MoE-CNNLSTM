"""Fig. 6: structural feasibility and partition quality by K."""
import argparse
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

RECOMMENDED_K = 6
FALLBACK_START_K = 7  # K >= 7 触发 N_min=80 fallback

# ============================================================
# 数据（聚类指标来自 modeling pool）
# ============================================================
K_values = np.array([2, 3, 4, 5, 6, 7, 8, 9])

# K=8 在新评估下因 min cluster size 23 < 30 被 SKIP, FPI/IPE/CII 用 NaN 标记
FPI = np.array([0.084, 0.075, 0.074, 0.060, 0.072, 0.081, np.nan, 0.077])
IPE = np.array([0.081, 0.078, 0.096, 0.074, 0.081, 0.090, np.nan, 0.082])
CII = np.array([0.839, 0.967, 0.946, 0.777, 0.724, 0.704, np.nan, 0.650])

# 每个 K 对应的最小分区样本量
MIN_PARTITION = np.array([1316, 711, 451, 424, 319, 61, 23, 70])

FALLBACK_MASK = K_values >= FALLBACK_START_K
SKIPPED_MASK = np.array([False, False, False, False, False, False, True, False])


# ============================================================
# 通用绘图函数
# ============================================================
def plot_metric(ax, x, y, title, ylabel,
                recommended_k=RECOMMENDED_K,
                fallback_start=FALLBACK_START_K,
                line_color="#534AB7", fmt=".3f",
                show_skip_label=True,
                local_optima=None):
    """
    local_optima: list of (k, label, color),在指定 K 处加竖线标记局部最优
    """
    fallback_mask = x >= fallback_start
    valid_mask = ~np.isnan(y)
    solid_mask = (~fallback_mask) & valid_mask
    fallback_valid_mask = fallback_mask & valid_mask
    skip_mask = ~valid_mask

    # Fallback 阴影带
    ax.axvspan(fallback_start - 0.5, x.max() + 0.5,
               alpha=0.12, color="#D85A30", zorder=0)

    # 仅连接无 fallback 范围内的有效点。K=8 未评估，不能跨点连线。
    ax.plot(x[solid_mask], y[solid_mask], '-', color=line_color,
            linewidth=1.5, alpha=0.7, zorder=2)

    # 实心 marker: 推荐范围 (K ≤ 6, 有效)
    ax.plot(x[solid_mask], y[solid_mask], 'o',
            color=line_color, markersize=9,
            markerfacecolor=line_color, markeredgecolor='black',
            markeredgewidth=1.0, zorder=3,
            label='Independent training (no fallback)')

    # 空心 marker: fallback 触发 + 有效 (K=7, 9)
    ax.plot(x[fallback_valid_mask], y[fallback_valid_mask], 'o',
            color=line_color, markersize=9,
            markerfacecolor='white', markeredgecolor=line_color,
            markeredgewidth=1.8, zorder=3,
            label='Fallback triggered')

    # 灰色 X marker: 评估 SKIP (K=8, 最小分区 < 30)
    if skip_mask.any() and show_skip_label:
        # K=8 没有 FPI/IPE/CII 值,在 X 轴附近用灰 X 标记
        # y 值用其他点的中位数高度
        valid_y = y[valid_mask]
        if len(valid_y) > 0:
            y_skip = np.median(valid_y)
        else:
            y_skip = 0
        ax.plot(x[skip_mask], [y_skip] * skip_mask.sum(), 'X',
                color='gray', markersize=11, alpha=0.7, zorder=3,
                label='Unevaluated (min size < 30)')

    # 数值标签
    for xi, yi in zip(x, y):
        if np.isnan(yi):
            continue
        ax.annotate(f"{yi:{fmt}}", xy=(xi, yi),
                    xytext=(0, 10), textcoords="offset points",
                    ha='center', fontsize=8.5, color='black')

    # 推荐竖线 (K=6)
    ax.axvline(recommended_k, color="#0F6E56", linestyle=':',
               linewidth=2.0, alpha=0.85, zorder=1,
               label=f'Selected: K={recommended_k}')

    # 用户指定的局部最优标记
    if local_optima:
        for opt_k, opt_label, opt_color in local_optima:
            ax.axvline(opt_k, color=opt_color, linestyle='--',
                       linewidth=1.2, alpha=0.6, zorder=1,
                       label=opt_label)

    ax.set_xlabel("Number of partitions (K)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='500')
    ax.set_xticks(x)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=7.5, framealpha=0.9)


def plot_min_partition(ax, x, min_partition,
                       recommended_k=RECOMMENDED_K,
                       threshold=80,
                       fallback_start=FALLBACK_START_K):
    """绘制最小分区样本量及 no-fallback 可行性阈值。"""
    feasible = min_partition >= threshold

    # K>=7 为 fallback 区域
    ax.axvspan(fallback_start - 0.5, x.max() + 0.5,
               alpha=0.12, color="#D85A30", zorder=0)

    # 该面板不存在缺失值，因此可以连接全部样本量点
    ax.plot(x, min_partition, '-', color="#378ADD",
            linewidth=1.5, alpha=0.75, zorder=2)

    # 可行配置使用实心点；不可行配置使用空心点
    ax.plot(x[feasible], min_partition[feasible], 'o',
            color="#378ADD", markersize=9,
            markerfacecolor="#378ADD", markeredgecolor='black',
            markeredgewidth=1.0, zorder=3,
            label='Feasible (no fallback)')
    ax.plot(x[~feasible], min_partition[~feasible], 'o',
            color="#D85A30", markersize=9,
            markerfacecolor='white', markeredgecolor="#D85A30",
            markeredgewidth=1.8, zorder=3,
            label='Infeasible (fallback)')

    # 最小样本量阈值
    ax.axhline(threshold, color="#A32D2D", linestyle='--',
               linewidth=1.8, zorder=1,
               label=r'$N_{min}=80$')

    # 标出选定的 K=6
    selected_idx = np.where(x == recommended_k)[0][0]
    ax.plot(recommended_k, min_partition[selected_idx], marker='*',
            markersize=18, markerfacecolor="#0F6E56",
            markeredgecolor='black', markeredgewidth=0.8,
            linestyle='none', zorder=4,
            label=f'Selected: K={recommended_k}')
    ax.axvline(recommended_k, color="#0F6E56", linestyle=':',
               linewidth=2.0, alpha=0.85, zorder=1)

    for xi, yi in zip(x, min_partition):
        ax.annotate(f"{yi}", xy=(xi, yi),
                    xytext=(0, 9), textcoords="offset points",
                    ha='center', fontsize=8.5, color='black')

    # 对数轴使 23、61、70 与阈值 80 的差异清晰可见
    ax.set_yscale('log')
    ax.set_yticks([20, 40, 80, 160, 320, 640, 1280])
    ax.get_yaxis().set_major_formatter(ScalarFormatter())
    ax.set_ylim(18, 1800)
    ax.set_xlabel("Number of partitions (K)", fontsize=11)
    ax.set_ylabel("Minimum partition sample size", fontsize=11)
    ax.set_title("(d) Structural feasibility of partitioning",
                 fontsize=12, fontweight='500')
    ax.set_xticks(x)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=7.5, framealpha=0.9)


# ============================================================
# 主图
# ============================================================
def draw(output):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel a: FPI
    plot_metric(axes[0, 0], K_values, FPI,
                title="(a) FPI: lower = sharper partitioning",
                ylabel="FPI (Fuzzy Performance Index)",
                line_color="#534AB7", fmt=".3f",
                local_optima=[
                    (5, 'FPI local min at K=5', '#A32D2D'),
                ])

    # Panel b: IPE - 类似 FPI,K=5 局部最低
    plot_metric(axes[0, 1], K_values, IPE,
                title="(b) IPE: lower = more confident assignment",
                ylabel="IPE (Improved Partition Entropy)",
                line_color="#1D9E75", fmt=".3f",
                local_optima=[
                    (5, 'IPE local min at K=5', '#A32D2D'),
                ])

    # Panel c: CII - K=6 是无 fallback 区最优
    plot_metric(axes[1, 0], K_values, CII,
                title="(c) CII: lower = clusters more independent",
                ylabel="CII (Cluster Independence Index)",
                line_color="#D85A30", fmt=".3f")

    # Panel d: 最小分区样本量与结构可行性
    plot_min_partition(axes[1, 1], K_values, MIN_PARTITION)

    plt.tight_layout()
    plt.savefig(output, dpi=200, bbox_inches='tight', pad_inches=0.3)
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
