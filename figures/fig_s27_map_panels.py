"""Fig. S27(a–l): comparison maps from the three prepared SOC products."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

FIG16_COLORS = [
    (0.00, "#a83214"),
    (0.16, "#df6f24"),
    (0.32, "#f7dc4f"),
    (0.48, "#b2db45"),
    (0.64, "#3ab852"),
    (0.78, "#148c6e"),
    (0.90, "#145c85"),
    (1.00, "#092145"),
]
CMAP = LinearSegmentedColormap.from_list("arcgis_soc", FIG16_COLORS, N=256)
CMAP.set_bad("#ffffff")
NORM = Normalize(vmin=10, vmax=85, clip=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#000000",
    "text.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})

SCALE_KM = 40.0
W_KM = SCALE_KM * 1.25  # 50 km
H_KM = SCALE_KM * 0.90  # 36 km
PX_M = 125.0            # 400 x 288 px


def draw_arcgis_scalebar(ax):
    """Inset cleanly so '16 km' never touches the right black border."""
    bar_km = 16.0
    x1 = W_KM / 2.0 - 0.115 * W_KM
    x0 = x1 - bar_km
    y0 = -H_KM / 2.0 + 0.055 * H_KM
    bh = 0.032 * H_KM

    pad = Rectangle(
        (x0 - 0.045 * W_KM, y0 - 0.025 * H_KM),
        bar_km + 0.145 * W_KM,
        bh + 0.105 * H_KM,
        fc="white", ec="none", alpha=0.90, zorder=7,
    )
    ax.add_patch(pad)
    seg = bar_km / 4.0
    for s in range(4):
        fc = "black" if s % 2 == 0 else "white"
        ax.add_patch(Rectangle((x0 + s * seg, y0), seg, bh, fc=fc, ec="black", lw=0.5, zorder=8))
    ax.text(x0, y0 + bh + 0.014 * H_KM, "0", ha="center", va="bottom", fontsize=5.8, zorder=9)
    ax.text(x0 + bar_km / 2.0, y0 + bh + 0.014 * H_KM, "8", ha="center", va="bottom", fontsize=5.8, zorder=9)
    ax.text(x1 + 0.018 * W_KM, y0 + bh + 0.014 * H_KM, "16 km", ha="center", va="bottom", fontsize=5.8, zorder=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with aligned maps (4 windows × 3 products × 288 × 400), in SOC-stock units")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cols = ("NEC", "NA", "NEC", "NA")
    model_names = ("UGMM-MoE-CNNLSTM", "ML-CNN", "SoilGrids 2.0")
    with np.load(args.input, allow_pickle=False) as dataset:
        maps_all = np.asarray(dataset["maps"], dtype=np.float32)
    if maps_all.shape != (4, 3, 288, 400):
        parser.error("maps must have shape (4, 3, 288, 400)")
    maps_all = np.where(np.isfinite(maps_all).all(axis=1, keepdims=True), maps_all, np.nan)

    # Exact figure size and tight grid spacing for the 3 x 4 spatial comparison panels
    fig, axs = plt.subplots(3, 4, figsize=(7.6, 4.35), dpi=300)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.105, wspace=0.035, hspace=0.045)

    for j, reg_lbl in enumerate(cols):
        for r in range(3):
            ax = axs[r, j]
            letter = f"({chr(97 + 4 * r + j)})"
            ax.imshow(
                maps_all[j][r],
                extent=(-W_KM / 2.0, W_KM / 2.0, -H_KM / 2.0, H_KM / 2.0),
                aspect="auto",
                interpolation="nearest",
                cmap=CMAP,
                norm=NORM,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#000000")
                sp.set_linewidth(0.85)

            # Clean (a)-(l) top-left
            ax.text(
                0.025, 0.96, letter,
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.8, fontweight="bold", color="black",
                bbox=dict(fc="white", ec="none", alpha=0.90, pad=0.9),
                zorder=9,
            )

            # Clean Fig. 16(g)-(l)-style top-right white box
            ax.text(
                0.975, 0.96,
                f"Model: {model_names[r]}\nRegion: {reg_lbl}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=5.8, color="black", linespacing=1.15,
                bbox=dict(fc="white", ec="none", alpha=0.90, pad=1.2),
                zorder=9,
            )

            if r == 2:
                draw_arcgis_scalebar(ax)

    # Compact colorbar directly under Row 3 with unit right beside >=85 tick
    cax = fig.add_axes([0.19, 0.050, 0.48, 0.025])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP),
        cax=cax, orientation="horizontal",
        ticks=[10, 25, 40, 55, 70, 85],
    )
    cb.outline.set_edgecolor("#000000")
    cb.outline.set_linewidth(0.75)
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=1.5)
    cb.ax.set_xticklabels(["≤10", "25", "40", "55", "70", "≥85"])
    fig.text(0.682, 0.062, "SOC stock (Mg C ha⁻¹)", ha="left", va="center", fontsize=8.2, fontweight="bold")

    fig.savefig(args.output, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
