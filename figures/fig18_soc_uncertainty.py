"""Fig. 18: predicted SOC stock and inter-fold SD."""
import argparse
from pathlib import Path
import csv
import numpy as np

from _uncertainty_plots import plot_main_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV columns: region,soc_stock,inter_fold_sd; region codes: CN, US.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {code: ([], [], name) for code, name in (("CN", "China (NEC)"), ("US", "USA (NA)"))}
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            x, y, _ = data[row["region"]]
            x.append(float(row["soc_stock"]))
            y.append(float(row["inter_fold_sd"]))
    if any(not x or not np.isfinite([x, y]).all() for x, y, _ in data.values()):
        parser.error("provide nonempty, finite pairs for CN and US")
    data = {code: (np.asarray(x), np.asarray(y), name) for code, (x, y, name) in data.items()}
    plot_main_figure(data, (29.0, 61.0), args.output)


if __name__ == "__main__":
    main()
