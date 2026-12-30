"""Shared map styling and reprojection from the final map panels."""
import numpy as np
from matplotlib.patches import Polygon, Rectangle
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

DENSITY_MAP = {
    0: 54.8,  # P1 (NEC)
    1: 57.0,  # P2 (NEC)
    2: 18.1,  # P3 (NA)
    3: 34.2,  # P4 (NA)
    4: 34.5,  # P5 (NA)
    5: 81.8,  # P6 (NEC)
}
PART_NAMES = {0: "P1", 1: "P2", 2: "P3", 3: "P4", 4: "P5", 5: "P6"}


def reproject_partition_to_wgs84(tif_path, max_dim=1200):
    with rasterio.open(tif_path) as src:
        dst_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        scale = max(width, height) / float(max_dim)
        if scale > 1.0:
            new_w = int(round(width / scale))
            new_h = int(round(height / scale))
            transform = transform * transform.scale(width / new_w, height / new_h)
            width, height = new_w, new_h

        dst = np.full((height, width), -1, dtype=np.int16)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=-1,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=-1,
            resampling=Resampling.nearest,
        )
        left = transform.c
        top = transform.f
        right = left + transform.a * width
        bottom = top + transform.e * height
        extent = [left, right, bottom, top]
        return dst, extent


def label_centroids(arr, extent, valid_codes):
    h, w = arr.shape
    left, right, bottom, top = extent
    xs = np.linspace(left, right, w)
    ys = np.linspace(top, bottom, h)
    out = {}
    for code in valid_codes:
        mask = (arr == code)
        if mask.sum() < 50:
            continue
        ri, ci = np.where(mask)
        out[code] = (float(np.median(xs[ci])), float(np.median(ys[ri])))
    return out


def draw_compass_rose(ax, x_frac=0.088, y_frac=0.875, size_frac=0.038):
    """Draw the compact, black-and-white compass rose used in main-text Fig. 9."""
    bbox = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    rx = size_frac
    ry = rx * (bbox.width * fig_w) / (bbox.height * fig_h)
    trans = ax.transAxes

    def point(angle, radius):
        theta = np.deg2rad(angle)
        return (x_frac + rx * radius * np.sin(theta),
                y_frac + ry * radius * np.cos(theta))

    # Adjacent tips share a corner; one black and one white face form each tip.
    angles = range(0, 360, 45)
    corners = [point(angle + (26 if angle % 90 == 0 else 19), 0.39)
               for angle in angles]
    for i, angle in enumerate(angles):
        tip = point(angle, 1.0 if angle % 90 == 0 else 0.70)
        for corner, fill in ((corners[i - 1], "#111111"), (corners[i], "white")):
            ax.add_patch(Polygon([(x_frac, y_frac), tip, corner], closed=True,
                                 facecolor=fill, edgecolor="#111111", linewidth=0.32,
                                 joinstyle="round", transform=trans, zorder=10))
    for angle, label, ha, va in ((0, "N", "center", "bottom"),
                                 (90, "E", "left", "center"),
                                 (180, "S", "center", "top"),
                                 (270, "W", "right", "center")):
        ax.text(*point(angle, 1.12), label, ha=ha, va=va, fontsize=5.5,
                color="#111111", transform=trans, zorder=11)


def draw_scale_bar(ax, total_km, mean_lat, x0_frac=0.33, y0_frac=0.055, bar_h_frac=0.015):
    """Draw a classic ArcGIS alternating black-and-white 4-segment scale bar."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    km_per_deg = 111.32 * np.cos(np.deg2rad(mean_lat))
    total_deg = total_km / km_per_deg
    x0 = xlim[0] + x0_frac * x_span
    y0 = ylim[0] + y0_frac * y_span
    bar_h = bar_h_frac * y_span

    # 4 segments: 0-1/4 (black), 1/4-1/2 (white), 1/2-3/4 (black), 3/4-1 (white) -> or [0, 1/4, 1/2, 1]
    seg_w = total_deg / 4.0
    colors = ["#111111", "white", "#111111", "white"]
    for i in range(4):
        rect = Rectangle((x0 + i * seg_w, y0), seg_w, bar_h,
                         facecolor=colors[i], edgecolor="#111111", linewidth=0.7, zorder=10)
        ax.add_patch(rect)

    labels = [
        (0.0, "0"),
        (0.25, f"{int(total_km / 4)}"),
        (0.50, f"{int(total_km / 2)}"),
        (1.00, f"{int(total_km)} km"),
    ]
    for frac, txt in labels:
        ha = "left" if frac == 1.0 else "center"
        x_txt = x0 + frac * total_deg - (0.04 * seg_w if frac == 1.0 else 0.0)
        ax.text(x_txt, y0 + bar_h * 1.35, txt, ha=ha, va="bottom", fontsize=7.6, color="#111111", zorder=11)


def format_dms_lon(val):
    hem = "W" if val < 0 else "E"
    return f"{int(round(abs(val)))}°0'0\"{hem}"


def format_dms_lat(val):
    hem = "N" if val >= 0 else "S"
    return f"{int(round(abs(val)))}°0'0\"{hem}"


def style_arcgis_map(ax, xlim, ylim, lon_ticks, lat_ticks):
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    # Match ArcGIS default WGS84 Plate Carree (1 deg lon = 1 deg lat), identical to manuscript maps
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")

    # Crisp black border, no gridlines
    for sp in ax.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.95)

    # Top longitude ticks & right vertical latitude ticks (exact manuscript style)
    ax.xaxis.set_ticks_position("top")
    ax.yaxis.set_ticks_position("right")
    ax.set_xticks(lon_ticks)
    ax.set_xticklabels([format_dms_lon(v) for v in lon_ticks], fontsize=8.3)
    ax.set_yticks(lat_ticks)
    ax.set_yticklabels([format_dms_lat(v) for v in lat_ticks], fontsize=8.3, rotation=90, va="center")
    ax.tick_params(axis="both", which="major", direction="out", length=3.5, width=0.8, pad=3, color="#111111")
