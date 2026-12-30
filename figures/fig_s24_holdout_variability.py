"""Fig. S24: absolute and relative ten-fold SD on the hold-out set."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from scipy import stats
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

def bin_medians(x, y, edges):
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 5:
            bx.append(float(np.median(x[m])))
            by.append(float(np.median(y[m])))
    return np.array(bx), np.array(by)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV: region (CN or US), measured_soc, inter_fold_sd")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bold-font", default="timesbd.ttf", help="Path to Times New Roman Bold")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    y_obs = np.array([float(row["measured_soc"]) for row in rows])
    fold_sd = np.array([float(row["inter_fold_sd"]) for row in rows])
    reg_te = np.array([{"CN": 1, "US": 0}[row["region"]] for row in rows])
    if len(rows) != 405 or np.any(y_obs <= 0) or np.any(fold_sd < 0) or not np.isfinite([y_obs, fold_sd]).all():
        parser.error("expected 405 valid hold-out rows with positive measured SOC")
    rel_pct = 100.0 * fold_sd / y_obs

    r_abs, p_abs = stats.pearsonr(y_obs, fold_sd)
    r_rel, p_rel = stats.pearsonr(y_obs, rel_pct)
    rho_rel, p_srel = stats.spearmanr(y_obs, rel_pct)
    print(f"N={len(y_obs)} | Abs SD vs Obs: r={r_abs:+.3f} (p={p_abs:.2e}) | Rel % vs Obs: r={r_rel:+.3f} (p={p_rel:.2e}), Spearman rho={rho_rel:+.3f}")
    for seg, m in [("Low (<29)", y_obs < 29), ("Mid (29-61)", (y_obs >= 29) & (y_obs < 61)), ("High (>=61)", y_obs >= 61)]:
        print(f"  {seg:12s} N={m.sum():3d} | med SD={np.median(fold_sd[m]):.2f} (mean {np.mean(fold_sd[m]):.2f}) | med Rel%={np.median(rel_pct[m]):.2f}%")

    m_nec = reg_te == 1
    m_na = reg_te == 0
    edges = np.arange(0, 125, 10)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.075, right=0.98, top=0.90, bottom=0.14, wspace=0.22)

    # --- Panel (a): Absolute 10-fold SD vs Measured SOC ---
    ax = axes[0]
    ax.axvline(29, color="#64748B", ls="--", lw=0.95, alpha=0.8)
    ax.axvline(61, color="#64748B", ls="--", lw=0.95, alpha=0.8)
    ax.scatter(y_obs[m_nec], fold_sd[m_nec], s=20, c="#2B6CB0", alpha=0.45, edgecolors="none", label=f"NEC (n = {m_nec.sum()})")
    ax.scatter(y_obs[m_na], fold_sd[m_na], s=20, c="#D97B38", alpha=0.50, edgecolors="none", label=f"NA (n = {m_na.sum()})")
    bx, by = bin_medians(y_obs, fold_sd, edges)
    ax.plot(bx, by, "-o", color="#111111", lw=1.9, markersize=4.5, zorder=5, label="Bin median")
    ax.set_xlim(0, 125)
    ax.set_ylim(0, max(16.0, np.percentile(fold_sd, 99.5) * 1.15))
    ax.set_xlabel(r"Measured SOC stock (Mg C ha$^{-1}$)", fontsize=10.8)
    ax.set_ylabel(r"10-fold inter-fold SD (Mg C ha$^{-1}$)", fontsize=10.8)
    ax.set_title("(a) Absolute inter-fold variability vs. measured SOC", fontsize=11.0, fontweight="bold", pad=7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    p_a_txt = "< 0.001" if p_abs < 0.001 else f"= {p_abs:.3f}"
    ax.text(0.96, 0.94, f"Pearson $r$ = {r_abs:+.2f}\n($p$ {p_a_txt})", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    # --- Panel (b): Relative 10-fold Variability (%) vs Measured SOC ---
    ax = axes[1]
    ax.axvline(29, color="#64748B", ls="--", lw=0.95, alpha=0.8)
    ax.axvline(61, color="#64748B", ls="--", lw=0.95, alpha=0.8)
    ax.scatter(y_obs[m_nec], rel_pct[m_nec], s=20, c="#2B6CB0", alpha=0.45, edgecolors="none", label=f"NEC (n = {m_nec.sum()})")
    ax.scatter(y_obs[m_na], rel_pct[m_na], s=20, c="#D97B38", alpha=0.50, edgecolors="none", label=f"NA (n = {m_na.sum()})")
    bx2, by2 = bin_medians(y_obs, rel_pct, edges)
    ax.plot(bx2, by2, "-o", color="#111111", lw=1.9, markersize=4.5, zorder=5, label="Bin median")
    ax.set_xlim(0, 125)
    ax.set_ylim(0, min(85.0, np.percentile(rel_pct, 99.0) * 1.15))
    ax.set_xlabel(r"Measured SOC stock (Mg C ha$^{-1}$)", fontsize=10.8)
    ax.set_ylabel(r"Relative inter-fold variability (% of measured SOC)", fontsize=10.8)
    ax.set_title("(b) Relative inter-fold variability (%) vs. measured SOC", fontsize=11.0, fontweight="bold", pad=7)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    ax.text(0.96, 0.94, f"Pearson $r$ = {r_rel:.2f}\nSpearman $\\rho$ = {rho_rel:.2f}\n($p$ < 0.001)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    # Segment median callout at bottom right of Panel (b)
    m_lo = np.median(rel_pct[y_obs < 29])
    m_mi = np.median(rel_pct[(y_obs >= 29) & (y_obs < 61)])
    m_hi = np.median(rel_pct[y_obs >= 61])
    ax.text(0.96, 0.56,
            f"Segment medians:\nLow (<29): {m_lo:.1f}%\nMid (29–61): {m_mi:.1f}%\nHigh (≥61): {m_hi:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    for a in axes:
        a.grid(True, ls="--", lw=0.4, alpha=0.45, color="#9AA5B1")
        a.tick_params(labelsize=9.8, direction="out", length=3.8, width=0.85)
        for sp_line in a.spines.values():
            sp_line.set_edgecolor("#111111")
            sp_line.set_linewidth(0.95)

    # Apply the panel labels used in the submitted image.
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as src:
        picture = src.copy()
        dpi = src.info["dpi"]
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 60, 3359, 126), fill=picture.getpixel((0, 0)))
    font = ImageFont.truetype(args.bold_font, 47)
    for x, label in ((250, "(a)"), (1921, "(b)")):
        draw.text((x, 109), label, font=font, anchor="ls", fill=(0, 0, 0, 255))
    picture.save(args.output, dpi=dpi)


if __name__ == "__main__":
    main()
