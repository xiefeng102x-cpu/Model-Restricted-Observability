"""Evaluate equality of the circuit and state-support designs on held-out MNIST."""
from pathlib import Path
import argparse
import csv

import numpy as np
import torch

import mro.runners.heldout as held


def make_readout(held, n_a):
    pool = held.geometry.build_pool(n_a)
    measurer = held.geometry.ConstrainedBasisMeasurer(pool)
    bases = np.asarray([(3,) * n_a, *measurer.basis_tuples])
    paulis = np.asarray(pool.all_tuples)
    coords = np.stack([
        np.flatnonzero(((paulis == 0) | (paulis == b)).all(axis=1) & (paulis != 0).any(axis=1))
        for b in bases
    ])
    rotations = np.concatenate([np.eye(pool.d, dtype=complex)[None], measurer.U_all])
    bits = (np.arange(pool.d)[:, None] >> np.arange(n_a - 1, -1, -1)) & 1
    signs = np.stack([
        np.where(paulis[c][None, :, :] != 0, (1 - 2 * bits)[:, None, :], 1).prod(axis=-1)
        / np.sqrt(pool.d) for c in coords
    ])
    pairs = np.concatenate([np.broadcast_to(coords[0], coords[1:].shape), coords[1:]], axis=1)
    ops = pool.all_matrices / np.sqrt(pool.d)
    return pool, coords, rotations, signs, pairs, ops


def evaluate(held, rho, jac, readout, energy):
    pool, coords, rotations, signs, pairs, ops = readout
    jac_pauli = held.geometry.pauli_coefficients(np.moveaxis(jac, -1, 0), pool.all_matrices).T
    u, s, _ = np.linalg.svd(jac_pauli, full_matrices=False)
    r = held.geometry.svd_rank(s, 1e-8)
    circuit = u[:, :r] @ u[:, :r].T
    values, vectors = np.linalg.eigh(rho)
    support = values > 1e-10
    k = int(support.sum())
    p = vectors[:, support] @ vectors[:, support].conj().T
    q = np.eye(pool.d) - p
    q_ops = q @ ops @ q
    projected = ops - q_ops + np.trace(q_ops, axis1=1, axis2=2)[:, None, None] * p / k
    state = (ops.reshape(len(ops), -1).conj() @ projected.reshape(len(ops), -1).T).real
    state = (state + state.T) * 0.5
    r_support = 2 * pool.d * k - k * k - 1
    gap = float(np.linalg.norm(circuit - state, "fro"))
    assert r == r_support and gap < 1e-7
    gradient = held.geometry.pauli_coefficients(-held.geometry.hermitian_log(rho), pool.all_matrices)
    probabilities = held.batch_probabilities(rho[None], rotations)[0]
    m = len(coords[0])
    noise = np.zeros((len(pairs), 2 * m, 2 * m))
    noise[:, :m, :m] = held.covariance(probabilities[0], signs[0], held.Z_SHOTS)
    noise[:, m:, m:] = held.covariance(probabilities[1:], signs[1:], held.EXTRA_SHOTS)
    results = []
    for lam in energy:
        scores, weights = [], []
        for projector in (circuit, state):
            prior = (lam / r) * projector
            rhs = (prior @ gradient)[pairs]
            w = np.linalg.solve(noise + prior[pairs[:, :, None], pairs[:, None, :]], rhs[..., None])[..., 0]
            scores.append(np.einsum("bi,bi->b", rhs, w))
            weights.append(w)
        basis_c, basis_s = (int(np.argmax(a)) for a in scores)
        score_rel = np.linalg.norm(scores[0] - scores[1], np.inf) / np.linalg.norm(scores[1], np.inf)
        w_delta = np.linalg.norm(weights[0][basis_s] - weights[1][basis_s]) / np.linalg.norm(weights[1][basis_s])
        assert score_rel < 1e-7 and w_delta < 1e-6
        results.append((lam, k, r, r_support, gap, basis_c + 1, basis_s + 1, score_rel, w_delta))
    return results


def run(inputs, output, seeds):
    configs = {n: make_readout(held, n) for n in (3, 4)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "mnist_boundary_records.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("seed", "stratum", "input_index", "n_a", "energy", "state_rank", "circuit_rank",
                         "support_rank", "projector_fro_gap", "circuit_basis", "support_basis",
                         "score_relative_gap", "weight_relative_gap"))
        for seed in seeds:
            ck = held.geometry.load_frozen_model(inputs, "mnist", seed)
            data_path = inputs / "data_splits" / f"mnist_seed{seed}_splits.npz"
            with np.load(data_path) as test:
                for group in ("target", "nontarget"):
                    for idx in (16, 17, 24, 25):
                        x = torch.from_numpy(test[f"x_test_{group}"][idx:idx + 1])
                        psi, dpsi = held.geometry.state_and_jacobian_clean(
                            x, ck["theta"], 5, ck["layer"], ck["ring_pairs"])
                        for n_a, config in configs.items():
                            rho, jac = held.geometry.reduced_rho_and_jac(psi, dpsi, 5, n_a)
                            writer.writerows((seed, group, idx, n_a, *stats)
                                             for stats in evaluate(held, rho, jac, config, held.ENERGIES))
            print(f"MNIST boundary: all settings checked for seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Unified-cohort input root")
    parser.add_argument("--seed", type=int, choices=held.SEEDS, help="Evaluate only the specified seed")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else held.SEEDS
    run(args.inputs, args.output, seeds)
