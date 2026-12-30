"""Fig. S23: training and hold-out sites and partition-mean sampling density."""
from pathlib import Path
import argparse
from fig_s25_external_profiles import map_furniture, map_view, verify_map_aspect
import _study_map_style as ref
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


MASK_COLOR = "#DCE2E8"
EDGE = "#545454"


def decorate(ax, ref, region, letter, bounds, rows):
    xlim, ylim = map_view(region)
    xmin, ymin, xmax, ymax = bounds
    assert xlim[0] < min(xmin, rows.lon.min()) <= max(xmax, rows.lon.max()) < xlim[1]
    assert ylim[0] < min(ymin, rows.lat.min()) <= max(ymax, rows.lat.max()) < ylim[1]
    map_furniture(ax, ref, region, 0.40)
    ax.text(-0.047, 1.032, f"({letter})", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="bottom")


def main(args):
    df = pd.read_csv(args.samples, keep_default_na=False)
    assert df.groupby(["region", "is_test_formal"]).size().to_dict() == {
        ("US", False): 1316, ("US", True): 146, ("CN", False): 2325, ("CN", True): 259
    }
    cfg = [
        ("NA", "US", args.na_raster, args.na_boundary, [2, 3, 4],
         {2: (-0.2, -0.35), 3: (0.4, -0.15), 4: (-0.35, 0.35)}),
        ("NEC", "CN", args.nec_raster, args.nec_boundary, [0, 1, 5],
         {0: (0.0, 0.45), 1: (0.4, -0.35), 5: (-0.5, 0.0)}),
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "ms_density", ["#D97B38", "#F2C94C", "#57B96F", "#2B8CBE", "#163A6B"], N=256)
    cmap.set_bad(color="white", alpha=0)
    norm = mpl.colors.Normalize(15., 85.)
    with mpl.rc_context({"font.family": "Times New Roman", "font.size": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        width, height, side = 9.5, 9.9, 4.05
        fig = plt.figure(figsize=(width, height), facecolor="white")
        def box(x, y, w=side, h=side):
            return (x / width, y / height, w / width, h / height)
        map_axes = []
        for col, (region, code, raster, shp, codes, offsets) in enumerate(cfg):
            arr, extent = ref.reproject_partition_to_wgs84(raster, max_dim=1200)
            outline = gpd.read_file(shp).to_crs(4326)
            rows = df[df.region.eq(code)]
            x = (0.40, 4.99)[col]
            a = fig.add_axes(box(x, 5.47))
            b = fig.add_axes(box(x, 0.97))
            map_axes.extend((a, b))
            for ax in (a, b):
                outline.boundary.plot(ax=ax, color=EDGE, linewidth=0.88, zorder=2)
            a.imshow(np.where(arr >= 0, 1., np.nan), extent=extent, origin="upper",
                     cmap=mpl.colors.ListedColormap([MASK_COLOR]), interpolation="nearest", zorder=1)
            tr, te = rows[~rows.is_test_formal], rows[rows.is_test_formal]
            a.scatter(tr.lon, tr.lat, s=(11, 9.5)[col], c="#2B6CB0", alpha=(0.62, 0.56)[col],
                      edgecolors="none", zorder=3)
            a.scatter(te.lon, te.lat, s=(28, 26)[col], marker="^", c="#C53030",
                      edgecolors="#1A1A1A", linewidths=0.4, zorder=4)
            boundary = Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=EDGE, label=f"{region} boundary")
            a.legend(handles=[
                boundary, Rectangle((0, 0), 1, 1, facecolor=MASK_COLOR, edgecolor="none", label="Cropland extent"),
                Line2D([], [], ls="none", marker="o", color="#2B6CB0", markersize=4.5,
                       label=f"Training pool (n = {len(tr):,})"),
                Line2D([], [], ls="none", marker="^", markerfacecolor="#C53030", markeredgecolor="#1A1A1A",
                       markeredgewidth=0.5, markersize=5, label=f"Held-out test (n = {len(te):,})"),
            ], loc="lower left", bbox_to_anchor=(0.008, 0.018), fontsize=7.2, frameon=False,
                handlelength=1.15, handletextpad=0.5, labelspacing=0.29)
            dens = np.full(arr.shape, np.nan, dtype=np.float32)
            for k, v in ref.DENSITY_MAP.items():
                dens[arr == k] = v
            im = b.imshow(dens, extent=extent, origin="upper", cmap=cmap, norm=norm,
                          interpolation="nearest", zorder=1)
            for k, (lon, lat) in ref.label_centroids(arr, extent, codes).items():
                dx, dy = offsets[k]
                b.text(lon+dx, lat+dy, f"{ref.PART_NAMES[k]}: {ref.DENSITY_MAP[k]:.1f}",
                       fontsize=8.7, fontweight="bold", ha="center", va="center", zorder=5,
                       bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#4A5568", alpha=0.88, lw=0.65))
            b.legend(handles=[boundary], loc="lower left", bbox_to_anchor=(0.008, 0.018),
                     fontsize=7.2, frameon=False, handlelength=1.15, handletextpad=0.5)
            decorate(a, ref, region, "ab"[col], outline.total_bounds, rows)
            decorate(b, ref, region, "cd"[col], outline.total_bounds, rows)

        cax = fig.add_axes(box(0.40, 0.52, 8.64, 0.16))
        cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
        cbar.set_ticks([18.1, 34.35, 55.9, 81.8],
                       labels=["18.1 (P3)", "34.2–34.5 (P4, P5)", "54.8–57.0 (P1, P2)", "81.8 (P6)"])
        cbar.set_label(r"Partition-mean sampling density (samples / $10^4\ \mathrm{km}^2$)",
                       fontsize=10, fontweight="bold")
        cbar.ax.tick_params(labelsize=8.6, length=3, width=0.75)
        fig.canvas.draw()
        for ax in map_axes:
            verify_map_aspect(ax)
        assert all(np.allclose((ax.get_position().width*width, ax.get_position().height*height),
                               (side, side)) for ax in map_axes)
        fig.savefig(args.output, dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="CSV: region (CN/US), is_test_formal (True/False), lon, lat")
    for option in ("na_raster", "nec_raster", "na_boundary", "nec_boundary", "output"):
        parser.add_argument(option, type=Path)
    main(parser.parse_args())
