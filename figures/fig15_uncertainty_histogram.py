"""Fig. 15: render one region's 2016–2020 inter-fold SD histogram."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", choices=["NEC", "NA"])
    p.add_argument("input", type=Path, help="Final regional inter-fold SD GeoTIFF")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "axes.unicode_minus": False})
    with rasterio.open(a.input) as src:
        sd = src.read(1, masked=True).compressed()
    sd = sd[np.isfinite(sd) & (sd >= 0)]
    xmax, lo, hi = np.percentile(sd, [99, 20, 80])
    counts, edges = np.histogram(sd, bins=80, range=(0, xmax))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.bar(edges[:-1], counts / 1e6, width=np.diff(edges), align="edge",
           color="#9ecae1", edgecolor="#4a78a8", linewidth=.4)
    for pct, value, color in [(20, lo, "red"), (80, hi, "blue")]:
        ax.axvline(value, color=color, ls="--", lw=1.6, label=f"{pct}th percentile ({value:.2f})")
    ax.set(xlim=(0, xmax), xlabel="Inter-fold SD of SOC stock (Mg C ha$^{-1}$)",
           ylabel=r"Frequency ($\times 10^{6}$)")
    ax.set_title(a.region, fontsize=13, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    ax.set_xlabel(r"Uncertainty (Mg C ha$^{-1}$)")
    fig.savefig(a.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
