"""Fig. S19: render the separate slope and nearest-sample distance panels."""
import argparse
import csv
from pathlib import Path
from _uncertainty_plots import plt, _scatter_panel, DPI, YLABEL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="CSV: region (CN/US), slope_deg, distance_km, inter_fold_sd")
    p.add_argument("output_directory", type=Path)
    a = p.parse_args()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    a.output_directory.mkdir(parents=True, exist_ok=True)
    for col, title, xlabel in [
        ("distance_km", "distance to nearest sample", "Distance to nearest sample (km)"),
        ("slope_deg", "slope", "Slope (deg)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        for ax, (region, name) in zip(axes, [("CN", "China (NEC)"), ("US", "USA (NA)")]):
            g = [r for r in rows if r["region"] == region]
            _scatter_panel(ax, [float(r[col] or "nan") for r in g],
                           [float(r["inter_fold_sd"] or "nan") for r in g],
                           title=name, xlabel=xlabel, ylabel=YLABEL, normalize=False)
        fig.suptitle(f"Uncertainty vs {title}", fontsize=11, y=1.0)
        fig.tight_layout()
        fig.savefig(a.output_directory / f"s19_{col}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
