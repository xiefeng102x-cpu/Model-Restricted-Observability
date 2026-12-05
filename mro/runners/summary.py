"""Rebuild Table 1, Figure S1, and the supplementary control summaries."""
import argparse
from pathlib import Path

from mro.analysis import controls, table1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Numerical archive data directory")
    parser.add_argument("--output", type=Path, default=Path("results/summary"))
    args = parser.parse_args()
    table1.run(args.data, args.output)
    controls.run(args.data, args.output)


if __name__ == "__main__":
    main()
