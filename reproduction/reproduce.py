"""Recreate Table 1 and Figure S1 from the supplied evaluation records."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from math import fsum, sqrt

import numpy as np

from plot_spectra import recreate_spectrum

SEEDS = tuple(range(42, 52))
GROUPS = ("target", "nontarget")
INPUTS = {1: (16, 17), 2: (24, 25)}
FAMILIES = {"task_null": "Readout-null", "isotropic": "Isotropic"}
CIRCUIT_BASIS = ("greedy", "circuit")
SUPPORT_BASIS_CIRCUIT = ("support", "circuit")
SUPPORT_BASIS_SUPPORT = ("support", "support")
COMPARISONS = {
    "Gradient-closure basis selection": (SUPPORT_BASIS_CIRCUIT, CIRCUIT_BASIS),
    "Circuit-tangent estimation": (SUPPORT_BASIS_SUPPORT, SUPPORT_BASIS_CIRCUIT),
}
ARMS = {arm for pair in COMPARISONS.values() for arm in pair}


def load_relative_errors(path):
    draws = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["run"]), int(row["seed"]), row["family"],
                   row["group"], int(row["input_index"]), int(row["draw"]))
            arm = (row["selector"], row["decoder"])
            readings = draws[key]
            if arm not in ARMS or arm in readings:
                raise ValueError(f"Unexpected or duplicate arm at {key}: {arm}")
            readings[arm] = (float(row["entropy_shift"]), float(row["estimate"]), int(row["basis"]))

    expected = {
        (run, seed, family, group, input_index, draw)
        for run, row_indices in INPUTS.items()
        for seed, family, group, input_index, draw
        in product(SEEDS, FAMILIES, GROUPS, row_indices, range(32))
    }
    if set(draws) != expected:
        raise ValueError("Incomplete or unexpected set of paired drift draws")

    squared_errors, squared_truth = defaultdict(list), defaultdict(list)
    for key in sorted(draws):
        readings = draws[key]
        if set(readings) != ARMS or len({result[0] for result in readings.values()}) != 1:
            raise ValueError(f"Unpaired ground truth at {key}")
        if readings[SUPPORT_BASIS_CIRCUIT][2] != readings[SUPPORT_BASIS_SUPPORT][2]:
            raise ValueError(f"Estimator comparison uses different bases at {key}")
        group = key[:3]
        truth = readings[CIRCUIT_BASIS][0]
        squared_truth[group].append(truth ** 2)
        for arm, (_, estimate, _) in readings.items():
            squared_errors[group, arm].append((estimate - truth) ** 2)

    return {
        (group, arm): sqrt(fsum(errors) / fsum(squared_truth[group]))
        for (group, arm), errors in squared_errors.items()
    }


def one_sided_signed_rank(differences):
    """Exact upper-tail probability of paired improvements, dropping zero differences."""
    ordered = sorted((abs(delta), delta > 0) for delta in differences if delta != 0)
    if not ordered:
        return None
    twice_ranks, observed = [], 0
    offset = 0
    while offset < len(ordered):
        end = offset + 1
        while end < len(ordered) and ordered[end][0] == ordered[offset][0]:
            end += 1
        twice_rank = offset + 1 + end
        twice_ranks.extend([twice_rank] * (end - offset))
        observed += twice_rank * sum(positive for _, positive in ordered[offset:end])
        offset = end
    counts = sum(
        sum(rank for rank, positive in zip(twice_ranks, signs) if positive) >= observed
        for signs in product((False, True), repeat=len(twice_ranks))
    )
    return counts / (2 ** len(twice_ranks))


def write_tables(path, relative_errors):
    with (path / "table1_seed_errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "seed", "drift", "selector", "estimator", "relative_error"))
        for (group, arm), error in sorted(relative_errors.items()):
            run, seed, family = group
            writer.writerow((run, seed, FAMILIES[family], *arm, f"{error:.17g}"))

    with (path / "table1_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "drift", "method", "baseline_mean", "circuit_mean",
                         "wins", "seeds", "one_sided_wilcoxon_p", "ci_low", "ci_high"))
        for run, family, comparison in product(INPUTS, FAMILIES, COMPARISONS):
            baseline_arm, circuit_arm = COMPARISONS[comparison]
            baseline = [relative_errors[(run, seed, family), baseline_arm] for seed in SEEDS]
            circuit = [relative_errors[(run, seed, family), circuit_arm] for seed in SEEDS]
            differences = np.subtract(baseline, circuit)
            resamples = np.random.default_rng(20261205).choice(differences, (20_000, len(SEEDS)))
            low, high = np.quantile(resamples.mean(axis=1), (0.025, 0.975))
            p = one_sided_signed_rank(differences)
            writer.writerow((run, FAMILIES[family], comparison, f"{mean(baseline):.6f}",
                             f"{mean(circuit):.6f}", sum(differences > 0), len(SEEDS),
                             f"{p:.10f}" if p is not None else "", f"{low:.6f}", f"{high:.6f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing the extracted numerical CSV inputs")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    output = args.output
    inputs = args.data
    output.mkdir(parents=True, exist_ok=True)
    write_tables(output, load_relative_errors(inputs / "heldout_table1_estimates.csv"))
    recreate_spectrum(inputs / "four_qubit_jacobian_singular_values.csv", output)
    print(f"Table 1 and Figure S1 rebuilt in {output.resolve()}")


if __name__ == "__main__":
    main()
