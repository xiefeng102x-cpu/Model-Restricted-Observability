"""Replay the held-out parameter directions to measure the linearization error."""
from pathlib import Path
import argparse
import csv

import numpy as np
import pandas as pd
import torch

import mro.runners.heldout as held


def run(inputs, archived, output, seeds):
    output.mkdir(parents=True, exist_ok=True)
    fields = ("run", "seed", "stratum", "input_index", "family", "draw", "theta_norm",
              "entropy_exact", "entropy_linear", "z_total_variation")
    with (output / "finite_displacement_draws.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            ck = held.geometry.load_frozen_model(inputs, "bloodmnist", seed)
            theta = ck["theta"].double()
            for run, folder in ((1, "outputs"), (2, "replication")):
                record = pd.read_csv(archived / folder / f"seed_{seed}.csv")
                record = record[(record.energy == 0.001) & (record.selector == "greedy")]
                input_rows = held.held_out_inputs(inputs, seed, ck, run == 2)
                for position, (group, idx, sample) in enumerate(input_rows):
                    rng_id = position + 24 if run == 2 else position
                    x = torch.from_numpy(sample[None])
                    psi, dpsi = held.geometry.state_and_jacobian_clean(
                        x, theta, 8, ck["layer"], ck["ring_pairs"])
                    rho, jac = held.geometry.reduced_rho_and_jac(psi, dpsi, 8, held.N_A)
                    jc = held.geometry.pauli_coefficients(np.moveaxis(jac, -1, 0), held.POOL.all_matrices).T
                    jz = jc[held.COORDS[0]]
                    _, singular_z, right = np.linalg.svd(jz, full_matrices=True)
                    null = right.T[:, held.geometry.svd_rank(singular_z, 1e-6):]
                    gradient = np.einsum("ab,bap->p", -held.geometry.hermitian_log(rho), jac).real
                    entropy0 = held.geometry.von_neumann_entropy(rho)
                    raw = np.random.default_rng([20261205, seed, rng_id, 5]).standard_normal(
                        (held.DRAWS, theta.numel()))
                    for family, direction in zip(held.FAMILIES, ((raw @ null) @ null.T, raw)):
                        directions = direction / np.linalg.norm(direction, axis=1, keepdims=True)
                        check = record[(record.group == group) & (record.input_index == idx)
                                       & (record.family == family)].sort_values("draw")
                        assert check.draw.to_list() == list(range(held.DRAWS))
                        for draw, (unit, from_archive) in enumerate(zip(directions, check.itertuples(), strict=True)):
                            for norm in (0.05, from_archive.theta_norm):
                                delta = norm * unit
                                with torch.no_grad():
                                    states = held.geometry.simulate_final_state(
                                        x, theta + torch.from_numpy(delta.reshape(theta.shape)), 8,
                                        ck["layer"], ck["ring_pairs"]).reshape(held.D, -1).numpy()
                                displaced = states @ states.conj().T
                                delta_entropy = held.geometry.von_neumann_entropy(displaced) - entropy0
                                if norm == from_archive.theta_norm:
                                    np.testing.assert_allclose(delta_entropy, from_archive.entropy_shift,
                                                               atol=1e-11, rtol=1e-8)
                                tv = 0.5 * np.abs(np.diag(displaced - rho).real).sum()
                                writer.writerow(dict(run=run, seed=seed, stratum=group, input_index=idx,
                                                     family=family, draw=draw, theta_norm=norm,
                                                     entropy_exact=delta_entropy,
                                                     entropy_linear=float(gradient @ delta),
                                                     z_total_variation=float(tv)))
            print(f"Finite displacement: validated both runs for seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Unified-cohort input root")
    parser.add_argument("--archived", type=Path, required=True, help="Parent of the held-out outputs and replication directories")
    parser.add_argument("--seed", type=int, choices=held.SEEDS, help="Evaluate only the specified seed")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else held.SEEDS
    run(args.inputs, args.archived, args.output, seeds)
