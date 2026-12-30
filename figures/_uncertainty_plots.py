"""Shared plotting functions from the final 2016–2020 figures."""
import numpy as np
from scipy.stats import pearsonr, gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})

PERIOD = "2016–2020"
DPI = 300
CMAP = "plasma"
REGION_CODES = ("CN", "US")
XLABEL = "Predicted SOC stock (Mg C ha$^{-1}$)"
YLABEL = "Uncertainty (Mg C ha$^{-1}$)"

def pear(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan, int(m.sum())
    r, _ = pearsonr(x[m], y[m])
    return r, r * r, int(m.sum())


def _density(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return x, y, np.ones(len(x))
    try:
        fit = x.size if x.size <= 3000 else 3000
        idx = np.random.default_rng(0).choice(x.size, fit, replace=False)
        z = gaussian_kde(np.vstack([x[idx], y[idx]]))(np.vstack([x, y]))
    except Exception:
        z = np.ones(len(x))
    o = z.argsort()
    return x[o], y[o], z[o]


def _scatter_panel(ax, x, y, title=None, xlabel=None, ylabel=None, xlim=None,
                   panel_tag=None, label_fs=8, tick_fs=7, ann_fs=8,
                   square=True, show_cbar=True, cax=None, normalize=True):
    """单个密度散点面板。
    square=True  -> 绘图区强制正方形 (set_box_aspect); 用于 6 个分档小图。
    square=False -> 不强制方形, 由 GridSpec 撑满整格; 用于跨两行的大图(a/e)。
    show_cbar    -> 是否画 colorbar; cax 给定时画到该轴(共用色条)。
    返回 (sc, r, r2, n), sc 供外部建共用色条。
    """
    if square:
        ax.set_box_aspect(1)                       # ★ 绘图区强制正方形
    x = np.asarray(x, float); y = np.asarray(y, float)
    xs, ys, zs = _density(x, y)
    sc = ax.scatter(xs, ys, c=zs, s=5, cmap=CMAP, linewidths=0, rasterized=True)
    z = sc.get_array()
    if normalize:
        if z.size and z.max() > z.min():
            sc.set_array((z - z.min()) / (z.max() - z.min()))
        else:
            sc.set_array(np.zeros(z.size))
        sc.set_clim(0, 1)
    r, r2, n = pear(x, y)
    mm = np.isfinite(x) & np.isfinite(y)
    if mm.sum() >= 2:
        b, a = np.polyfit(x[mm], y[mm], 1)
        xr = np.array([np.nanmin(x), np.nanmax(x)]) if xlim is None else np.array(xlim)
        ax.plot(xr, b * xr + a, color="k", lw=1.1)
    digits = 3 if normalize else 2
    ax.text(0.05, 0.95, f"Pearson r = {r:.{digits}f}\n$R^2$ = {r2:.{digits}f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=ann_fs,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    if panel_tag:
        ax.text(0.95, 0.95, panel_tag, transform=ax.transAxes, va="top", ha="right",
                fontsize=ann_fs + 2, fontweight="bold")
    if title:  ax.set_title(title, fontsize=label_fs + 1)
    if xlabel: ax.set_xlabel(xlabel, fontsize=label_fs)
    if ylabel: ax.set_ylabel(ylabel, fontsize=label_fs)
    if xlim:   ax.set_xlim(xlim)
    ax.tick_params(labelsize=tick_fs)
    if show_cbar:
        if cax is None:
            cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])   # 薄色条贴在方形右侧
        cb = ax.figure.colorbar(sc, cax=cax)
        if len(zs):
            cb.set_ticks([float(zs.min()), float(zs.max())])
            cb.set_ticklabels(["low", "high"])
        cb.ax.tick_params(labelsize=tick_fs - 1)
    return sc, r, r2, n


def _density_cbar(fig, sc, ax, fraction=0.046, pad=0.02, fs=6):
    """给密度散点加一个定性 low/high 色条。ax 可为单个轴或轴列表(共用色条)。"""
    cb = fig.colorbar(sc, ax=ax, fraction=fraction, pad=pad)
    arr = sc.get_array()
    if arr is not None and len(arr):
        cb.set_ticks([float(np.min(arr)), float(np.max(arr))])
        cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=fs)
    return cb


def plot_main_figure(data, seg, out_path, xlabel=XLABEL, ylabel=YLABEL):
    """Fig.18: 左右两大图(a/e)跨两行, 中间 6 小图(b-d/f-h)方形, 全部保留坐标轴标签。

    版式策略: 用 constrained_layout 让 matplotlib 按各面板标签所需空间自动排布,
    从机制上避免 "Uncertainty"/"SOC stock" 标签与刻度、色条互相遮挡。
      - 大图 square=False, 填满两行(高/宽不强制为 1, 允许竖向偏长)。
      - 6 小图 square=True 方形; 每个都保留 ylabel='Uncertainty'、xlabel='SOC stock'。
      - 色条: 两大图各一条, 6 小图共用一条(贴小图块右侧), 均为定性 low/high。
      - 间距/留白由 set_constrained_layout_pads 控制; savefig 不用 bbox_inches='tight'
        (与 constrained_layout 冲突)。想加大留白就调大 w_pad/h_pad/wspace/hspace。
    """
    codes = REGION_CODES; cn, us = codes
    soc_cn, unc_cn, name_cn = data[cn]; soc_us, unc_us, name_us = data[us]
    lo, hi = seg

    fig = plt.figure(figsize=(17.0, 5.2), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.06, wspace=0.03, hspace=0.04)
    gs = fig.add_gridspec(2, 5, width_ratios=[2.0, 1, 1, 1, 2.0])

    # 大图: 跨两行、不强制方形, 保留完整坐标轴标签; 各配一条 low/high 色条
    ax_a = fig.add_subplot(gs[:, 0]); ax_e = fig.add_subplot(gs[:, 4])
    sc_a, *_ = _scatter_panel(ax_a, soc_cn, unc_cn, title=name_cn, xlabel=xlabel,
                              ylabel=ylabel, panel_tag="(a)", square=False, show_cbar=False)
    sc_e, *_ = _scatter_panel(ax_e, soc_us, unc_us, title=name_us, xlabel=xlabel,
                              ylabel=ylabel, panel_tag="(e)", square=False, show_cbar=False)
    _density_cbar(fig, sc_a, ax_a)
    _density_cbar(fig, sc_e, ax_e)

    segs = [(f"low (<{lo:.0f})", None, lo),
            (f"moderate ({lo:.0f}-{hi:.0f})", lo, hi),
            (f"high (\u2265{hi:.0f})", hi, None)]      # ≥ 取代 >=
    tcn, tus = ["(b)", "(c)", "(d)"], ["(f)", "(g)", "(h)"]

    def sm(soc, a, b):
        m = np.isfinite(soc)
        if a is not None: m &= soc >= a
        if b is not None: m &= soc < b
        return m

    # 小图: 方形; 每个都保留 ylabel/xlabel (按要求不删重复标签)
    small_axes, sc_small = [], None
    for j, (lab, a, b) in enumerate(segs):
        axc = fig.add_subplot(gs[0, 1 + j]); mc = sm(soc_cn, a, b)
        sc_small, *_ = _scatter_panel(axc, soc_cn[mc], unc_cn[mc], title=lab,
                                      xlabel="SOC stock", ylabel="Uncertainty",
                                      panel_tag=tcn[j], label_fs=7, tick_fs=6, ann_fs=7,
                                      square=True, show_cbar=False)
        axu = fig.add_subplot(gs[1, 1 + j]); mu = sm(soc_us, a, b)
        _scatter_panel(axu, soc_us[mu], unc_us[mu], xlabel="SOC stock", ylabel="Uncertainty",
                       panel_tag=tus[j], label_fs=7, tick_fs=6, ann_fs=7,
                       square=True, show_cbar=False)
        small_axes += [axc, axu]

    # 6 个小图共用一条 low/high 色条 (贴在小图块右侧)
    _density_cbar(fig, sc_small, small_axes, fraction=0.025, pad=0.02)

    fig.suptitle(f"Uncertainty vs predicted SOC stock ({PERIOD})  "
                 f"\u2014 top: {name_cn}, bottom: {name_us}", fontsize=10)
    fig.savefig(out_path, dpi=DPI)        # constrained_layout: 勿加 bbox_inches='tight'
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_slope_convergence(conv, out_path):
    codes = REGION_CODES
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, code in zip(axes, codes):
        rows, name = conv[code]
        labs = [r[0] for r in rows]; x = np.arange(len(labs))
        rs = [r[2] for r in rows]; rd = [r[3] for r in rows]; rc = [r[4] for r in rows]
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.plot(x, rs, "-o", color="#D7263D", label="r(slope, unc)", lw=2.0, ms=6, zorder=5)
        ax.plot(x, rd, "-s", color="#1B998B", label="r(dist, unc)", lw=1.3, ms=4, alpha=0.85)
        ax.plot(x, rc, "-^", color="#3D5A80", label="r(SOC, unc)", lw=1.3, ms=4, alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
        ax.set_xlabel("Slope threshold (deg)", fontsize=9)
        ax.set_title(name, fontsize=10); ax.grid(True, alpha=0.3, ls="--")
    axes[0].set_ylabel("Pearson r with uncertainty", fontsize=9)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Correlation vs slope threshold ", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_distance_binned_sd(binned, out_path):
    codes = REGION_CODES
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, code in zip(axes, codes):
        labs, ns, means, stds, name = binned[code]
        x = np.arange(len(labs))
        ax.bar(x, means, yerr=stds, capsize=3, color="#5B8FF9",
               edgecolor="black", linewidth=0.5, alpha=0.85)
        for i, (mn, nn, sd) in enumerate(zip(means, ns, stds)):
            if np.isfinite(mn):
                ax.text(i, mn + (sd if np.isfinite(sd) else 0) + 0.15,
                        f"n={nn}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
        ax.set_xlabel("Distance to nearest sample (km)", fontsize=9)
        ax.set_ylabel("Mean uncertainty SD (Mg C ha$^{-1}$)", fontsize=9)
        ax.set_title(name, fontsize=10); ax.grid(True, axis="y", alpha=0.3, ls="--")
    fig.suptitle("Uncertainty vs distance (binned mean ± SD)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path}")
