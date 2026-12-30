"""Fig. S20: correlations by slope threshold."""
import argparse
from pathlib import Path
import json

from _uncertainty_plots import plot_slope_convergence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with a convergence object keyed by CN and US.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    plot_slope_convergence(payload["convergence"], args.output)


if __name__ == "__main__":
    main()
