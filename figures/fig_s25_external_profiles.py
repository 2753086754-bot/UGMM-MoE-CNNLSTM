"""Fig. S25: independent SOC profile validation, 20 NEC and 238 NA sites."""
from pathlib import Path
import math
import argparse
import _study_map_style as ref

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

REGIONS = {
    "NEC": ("NEC_20.csv", "中国黑土区.shp", 20, 0.6284, "#B93B34", "^"),
    "NA": ("NA_238.csv", "美国黑土区.shp", 238, 0.5976, "#2B6CB0", "o"),
}


def scores(d):
    x, y = d.obs_soc_stock.to_numpy(), d.pred_soc_stock.to_numpy()
    e = y - x
    rmse = np.sqrt(np.mean(e**2))
    return (1 - np.sum(e**2) / np.sum((x - x.mean())**2), rmse,
            (np.percentile(x, 75) - np.percentile(x, 25)) / rmse,
            e[x >= 61].mean(), e[x < 29].mean())


def panel(ax, letter):
    ax.text(-0.055, 1.035, f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold", fontsize=12)


def map_view(region):
    """Use the manuscript's 1:1 angular aspect in square map frames."""
    xlim = (115.22, 135.40) if region == "NEC" else (-104.45, -88.725)
    top = 55.0 if region == "NEC" else 49.87
    return xlim, (top - (xlim[1] - xlim[0]), top)


def map_furniture(ax, ref, region, scale_x):
    china = region == "NEC"
    xlim, ylim = map_view(region)
    ref.style_arcgis_map(ax, xlim, ylim, [120, 130] if china else [-100, -95, -90],
                         [40, 45, 50] if china else [36, 40, 45, 48])
    ax.tick_params(axis="x", top=True, bottom=True, labeltop=True, labelbottom=True,
                   labelsize=7.7, pad=2, length=2.5)
    ax.tick_params(axis="y", left=not china, right=china, labelleft=not china,
                   labelright=china, labelsize=7.7, pad=2, length=2.5)
    comp_x, comp_y, comp_size = (0.063, 0.921, 0.035) if china else (0.93, 0.947, 0.027)
    ref.draw_compass_rose(ax, x_frac=comp_x, y_frac=comp_y, size_frac=comp_size)
    scale_y = 0.038
    ref.draw_scale_bar(ax, 800 if china else 660,
                       ylim[0] + scale_y * (ylim[1] - ylim[0]),
                       x0_frac=scale_x, y0_frac=scale_y, bar_h_frac=0.013)


def verify_map_aspect(ax):
    center = np.array([np.mean(ax.get_xlim()), np.mean(ax.get_ylim())])
    origin, east, north = ax.transData.transform(center + np.array([[0, 0], [1, 0], [0, 1]]))
    assert np.isclose(np.linalg.norm(east - origin), np.linalg.norm(north - origin))


def map_panel(ax, d, region, shp, color, marker, ref, raster):
    outline = gpd.read_file(shp).to_crs(4326)
    china = region == "NEC"
    arr, extent = ref.reproject_partition_to_wgs84(raster)
    mask_color = "#DCE2E8"
    ax.imshow(np.where(arr >= 0, 1.0, np.nan), extent=extent, origin="upper",
              cmap=mpl.colors.ListedColormap([mask_color]), interpolation="nearest", zorder=1)
    outline.boundary.plot(ax=ax, color="#545454", linewidth=0.88, zorder=2)
    ax.scatter(d.lon, d.lat, s=24 if china else 12, c=color, marker=marker,
               edgecolors="#272727" if china else "none", linewidths=0.35 if china else 0,
               alpha=0.9 if china else 0.72, zorder=4)
    xlim, ylim = map_view(region)
    map_furniture(ax, ref, region, 0.37)
    xmin, ymin, xmax, ymax = outline.total_bounds
    assert xlim[0] < min(xmin, d.lon.min()) <= max(xmax, d.lon.max()) < xlim[1]
    assert ylim[0] < min(ymin, d.lat.min()) <= max(ymax, d.lat.max()) < ylim[1]
    print(region, "outline fraction",
          round((xmax-xmin)/(xlim[1]-xlim[0]), 3), round((ymax-ymin)/(ylim[1]-ylim[0]), 3))
    legend = [
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#2C2C2C", linewidth=0.85,
                  label=f"{region} boundary"),
        Rectangle((0, 0), 1, 1, facecolor=mask_color, edgecolor="none", label="Cropland extent"),
        Line2D([], [], ls="none", marker=marker, color=color, markersize=4.8,
               label=f"Validation sites (n = {len(d)})"),
    ]
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.008, 0.018), fontsize=7,
              frameon=False, handlelength=1.12, labelspacing=0.28, handletextpad=0.47)


def scatter_panel(ax, d, region, color, marker, limit):
    x, y = d.obs_soc_stock, d.pred_soc_stock
    ax.plot([0, limit], [0, limit], color="#4A4F55", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.scatter(x, y, s=25 if region == "NEC" else 16, color=color, marker=marker,
               alpha=0.90 if region == "NEC" else 0.70, edgecolors="white",
               linewidths=0.35, zorder=2)
    ax.set(xlim=(0, limit), ylim=(0, limit),
           xlabel=r"Reference SOC stock (Mg C ha$^{-1}$)",
           ylabel=r"Predicted SOC stock (Mg C ha$^{-1}$)")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    r_squared, rmse, rpiq, hb, lb = scores(d)
    ax.text(0.045, 0.955,
            f"$R^2$ = {r_squared:.3f}\nRMSE = {rmse:.2f}\nRPIQ = {rpiq:.2f}\n"
            f"HB = {hb:+.2f}\nLB = {lb:+.2f}".replace("-", "−"),
            transform=ax.transAxes, va="top", ha="left", fontsize=8.2,
            linespacing=1.16, bbox=dict(fc="white", ec="#B5BCC3", lw=0.55, boxstyle="round,pad=0.33"))
    ax.text(0.955, 0.065, f"{region} (n = {len(d)})", transform=ax.transAxes,
            va="bottom", ha="right", color=color, fontweight="bold", fontsize=8.5)


def main(args):
    points = {}
    for region, (csv, _, n, r_squared, _, _) in REGIONS.items():
        d = pd.read_csv(getattr(args, region.lower() + "_csv"), keep_default_na=False, na_values=[""])
        assert len(d) == n and d.site_id.is_unique and d.region.eq(region).all()
        assert np.isfinite(d[["lon", "lat", "obs_soc_stock", "pred_soc_stock"]]).all().all()
        assert round(scores(d)[0], 4) == r_squared
        points[region] = d
        print(region, n, scores(d))
    stocks = pd.concat(points.values())[["obs_soc_stock", "pred_soc_stock"]]
    assert stocks.min().min() >= 0
    limit = math.ceil((stocks.max().max() + 2) / 20) * 20
    with mpl.rc_context({"font.family": "Times New Roman", "font.size": 9,
                         "mathtext.fontset": "stix", "axes.linewidth": 0.72,
                         "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "xtick.major.width": 0.65, "ytick.major.width": 0.65}):
        width, height, side = 9.8, 9.5, 3.95
        fig = plt.figure(figsize=(width, height), facecolor="white")
        def box(x, y):
            return [x / width, y / height, side / width, side / height]
        panels = []
        for i, (region, (_, shp, _, _, color, marker)) in enumerate(REGIONS.items()):
            y = 5.08 if i == 0 else 0.52
            ma = fig.add_axes(box(0.48, y))
            sc = fig.add_axes(box(5.51, y))
            panels.extend([ma, sc])
            key = region.lower()
            map_panel(ma, points[region], region, getattr(args, key + "_boundary"), color, marker,
                      ref, getattr(args, key + "_raster"))
            scatter_panel(sc, points[region], region, color, marker, limit)
            panel(ma, "ac"[i])
            panel(sc, "bd"[i])
        fig.canvas.draw()
        for ax in panels[::2]:
            verify_map_aspect(ax)
        assert all(np.allclose((ax.get_position().width*width, ax.get_position().height*height),
                               (side, side)) for ax in panels)
        fig.savefig(args.output, dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for region in ("nec", "na"):
        parser.add_argument(f"{region}_csv", type=Path, help="CSV: site_id,region,lon,lat,obs_soc_stock,pred_soc_stock")
        parser.add_argument(f"{region}_boundary", type=Path)
        parser.add_argument(f"{region}_raster", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
