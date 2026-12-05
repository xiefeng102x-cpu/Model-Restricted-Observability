"""Recreate the matched-risk, finite-displacement, and MNIST boundary tables."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import csv

import numpy as np

from reproduce import FAMILIES, INPUTS, SEEDS, one_sided_signed_rank

ENERGIES = (0.00025, 0.001, 0.004)
NORMS = (0.05, 0.15, 0.25)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def matched_risk(data):
    paired = defaultdict(dict)
    for row in read_rows(data / "heldout_matched_risk_estimates.csv"):
        key = (int(row["run"]), int(row["seed"]), row["family"], float(row["energy"]),
               row["group"], int(row["input_index"]), int(row["draw"]))
        arm = row["selector"]
        if arm not in ("support", "circuit") or arm in paired[key]:
            raise ValueError(f"Unexpected selector at {key}")
        paired[key][arm] = (float(row["entropy_shift"]), float(row["estimate"]))
    levels = list(product(INPUTS, SEEDS, FAMILIES, ENERGIES))
    grouped = defaultdict(list)
    for key, arms in sorted(paired.items()):
        truth_s, support = arms["support"]
        truth_c, circuit = arms["circuit"]
        if truth_s != truth_c:
            raise ValueError(f"Unpaired ground truth at {key}")
        grouped[key[:4]].append((truth_s, support, circuit))
    if set(grouped) != set(levels) or any(len(grouped[level]) != 128 for level in levels):
        raise ValueError("Incomplete matched-risk input grid")
    errors = {}
    for level, values in grouped.items():
        y, support, circuit = np.array(values).T
        errors[level] = np.sqrt(np.sum((np.stack([support, circuit]) - y) ** 2, axis=1) / np.sum(y**2))
    for run, family, energy in product(INPUTS, FAMILIES, ENERGIES):
        baseline, circuit = np.array([errors[run, s, family, energy] for s in SEEDS]).T
        delta = baseline - circuit
        samples = np.random.default_rng(20261205).choice(delta, (20_000, len(delta))).mean(axis=1)
        lower, upper = np.quantile(samples, (0.025, 0.975))
        yield (run, FAMILIES[family], energy, baseline.mean(), circuit.mean(),
               int(np.count_nonzero(delta > 0)), one_sided_signed_rank(delta), lower, upper)


def finite_displacement(data):
    grouped = defaultdict(list)
    identifiers = set()
    for row in read_rows(data / "finite_displacement_draws.csv"):
        key = (int(row["run"]), int(row["seed"]), row["family"], float(row["theta_norm"]))
        ident = (*key, row["stratum"], int(row["input_index"]), int(row["draw"]))
        if ident in identifiers:
            raise ValueError(f"Duplicate displacement at {ident}")
        identifiers.add(ident)
        grouped[key].append(tuple(float(row[c]) for c in ("entropy_exact", "entropy_linear", "z_total_variation")))
    expected = set(product(INPUTS, SEEDS, FAMILIES, NORMS))
    if set(grouped) != expected:
        raise ValueError("Unexpected finite displacement groups")
    summary = {}
    for key, values in grouped.items():
        if len(values) != (128 if key[-1] == 0.05 else 64):
            raise ValueError(f"Unexpected draw count at {key}")
        truth, linear, tv = np.array(values).T
        if not np.isfinite(values).all() or np.any(tv < 0):
            raise ValueError(f"Invalid diagnostic at {key}")
        summary[key] = (np.linalg.norm(truth - linear) / np.linalg.norm(truth), tv.mean())
    for run, family, norm in product(INPUTS, FAMILIES, NORMS):
        error, tv = np.array([summary[run, s, family, norm] for s in SEEDS]).T
        yield run, FAMILIES[family], norm, np.median(error), np.median(tv)


def mnist_boundary(data):
    rows = read_rows(data / "mnist_boundary_records.csv")
    ids = {(int(r["seed"]),r["stratum"],int(r["input_index"]),int(r["n_a"]),float(r["energy"])) for r in rows}
    expected = set(product(SEEDS, ("target", "nontarget"), (16,17,24,25), (3,4), ENERGIES))
    if ids != expected or len(rows) != len(ids):
        raise ValueError("Unexpected MNIST input grid")
    for size in (3, 4):
        n_rows = [r for r in rows if int(r["n_a"]) == size]
        ranks = {tuple(int(r[field]) for field in ("state_rank", "circuit_rank", "support_rank")) for r in n_rows}
        (k, r_c, r_s), = ranks
        agree = sum(r["circuit_basis"] == r["support_basis"] for r in n_rows)
        maxima = [max(float(r[name]) for r in n_rows)
                  for name in ("projector_fro_gap", "score_relative_gap", "weight_relative_gap")]
        yield size, k, r_c, r_s, len(n_rows) // len(ENERGIES), agree, len(n_rows), *maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing the extracted numerical CSV inputs")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    out = args.output
    data = args.data
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "matched_risk_summary.csv",
               ("run", "drift", "lambda", "support_mean", "circuit_mean", "wins",
                "one_sided_p", "ci_low", "ci_high"), matched_risk(data))
    write_rows(out / "finite_displacement_summary.csv",
               ("run", "drift", "theta_norm", "median_seed_relative_error",
                "median_seed_mean_z_tv"), finite_displacement(data))
    write_rows(out / "mnist_boundary_summary.csv",
               ("n_a", "density_rank", "circuit_rank", "support_rank", "model_input_pairs",
                "same_selected_basis", "risk_design_cases", "max_projector_fro_gap",
                "max_score_relative_gap", "max_weight_relative_gap"), mnist_boundary(data))
    print(f"Supplementary control summaries rebuilt in {out.resolve()}")


if __name__ == "__main__":
    main()
