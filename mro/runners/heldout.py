"""Prospectively specified held-out input test of support versus circuit measurement risk."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import mro.models.geometry as geometry

SEEDS = tuple(range(42, 52))
Z_SHOTS = 10_000
EXTRA_SHOTS = 24_000
ENERGIES = (0.001, 0.00025, 0.004)
PRIORS = ("circuit", "support", "ambient")
FAMILIES = ("task_null", "isotropic")
DRAWS = 32
N_A = 5
POOL = geometry.build_pool(N_A)
D = POOL.d
OPS = POOL.all_matrices / np.sqrt(D)
N_OPS = len(OPS)
CBM = geometry.ConstrainedBasisMeasurer(POOL)
BASIS_TUPLES = [(3,) * N_A, *CBM.basis_tuples]
ROTATIONS = np.concatenate([np.eye(D, dtype=complex)[None], CBM.U_all])
PAULIS = np.asarray(POOL.all_tuples)
BIT_SIGNS = 1 - 2 * ((np.arange(D)[:, None] >> np.arange(N_A - 1, -1, -1)) & 1)
COORDS = np.stack([
    np.flatnonzero(((PAULIS == 0) | (PAULIS == basis)).all(axis=1) & (PAULIS != 0).any(axis=1))
    for basis in np.asarray(BASIS_TUPLES)
])
assert N_OPS == D * D - 1 and COORDS.shape == (243, D - 1)
SIGNS = np.stack([
    np.where(PAULIS[coords][None, :, :] != 0, BIT_SIGNS[:, None, :], 1).prod(axis=-1) / np.sqrt(D)
    for coords in COORDS
])
PAIR_COORDS = np.concatenate([np.broadcast_to(COORDS[0], COORDS[1:].shape), COORDS[1:]], axis=1)
EN_PAIRS = tuple((selector, decoder) for selector, decoder in product(PRIORS, repeat=2))


def held_out_inputs(inputs, seed, ck, replication):
    with np.load(inputs / "data_splits" / f"bloodmnist_seed{seed}_splits.npz") as data:
        known = np.concatenate([
            data[key] for key in ("x_train_target", "x_train_nontarget", "x_val_target", "x_val_nontarget")
        ] + [ck[k].numpy().reshape(-1, data["x_test_target"].shape[1])
             for k in ("x_ref", "x_canary_target", "x_canary_test")])
        groups = ("target", "nontarget")
        rows = (24, 25) if replication else (16, 17)
        if replication:
            known = np.concatenate([known, *(data[f"x_test_{g}"][[16, 17]] for g in groups)])
        chosen = [(group, i, data[f"x_test_{group}"][i].copy()) for group in groups for i in rows]
    for _, _, x in chosen:
        assert not np.any(np.all(known == x, axis=1)), f"Input repeated in reference, train or validation: {seed}"
    assert len(np.unique([x for _, _, x in chosen], axis=0)) == len(chosen)
    return chosen


def batch_probabilities(rhos, rotations):
    rotated = rotations[None, :, :, :] @ rhos[:, None, :, :] @ rotations[None, :, :, :].conj().swapaxes(-1, -2)
    p = np.maximum(np.diagonal(rotated, axis1=-2, axis2=-1).real, 0)
    return p / p.sum(axis=-1, keepdims=True)


def covariance(p, features, shots):
    mean = np.einsum("...n,...nd->...d", p, features)
    cov = np.einsum("...n,...ni,...nj->...ij", p, features, features) - mean[..., :, None] * mean[..., None, :]
    # Tiny numerical floor applied identically, including to duplicate independent Pauli readings.
    return cov / shots + np.eye(features.shape[-1]) * 1e-12


def priors_for_reference(rho, E):
    values, vectors = np.linalg.eigh(rho)
    support = values > 1e-10
    k = int(support.sum())
    P = vectors[:, support] @ vectors[:, support].conj().T
    Q = np.eye(D) - P
    removed = Q @ OPS @ Q
    support_ops = OPS - removed + np.trace(removed, axis1=1, axis2=2)[:, None, None] * P / k
    op_rows = OPS.reshape(N_OPS, -1)
    support_gram = (op_rows.conj() @ support_ops.reshape(N_OPS, -1).T).real
    support_gram = (support_gram + support_gram.T) / 2
    rank = 2 * D * k - k * k - 1
    assert abs(np.trace(support_gram) - rank) < 1e-7
    assert np.linalg.norm(Q @ support_ops @ Q) < 1e-8
    return {
        "circuit": (E @ E.T, E.shape[1]),
        "support": (support_gram, rank),
        "ambient": (np.eye(N_OPS), N_OPS)
    }, k


def fit_designs(grams, g, probs):
    z_cov = covariance(probs[0], SIGNS[0], Z_SHOTS)
    alt_cov = covariance(probs[1:], SIGNS[1:], EXTRA_SHOTS)
    m = D - 1
    noise = np.zeros((len(PAIR_COORDS), 2 * m, 2 * m))
    noise[:, :m, :m] = z_cov
    noise[:, m:, m:] = alt_cov
    z_full_cov = covariance(probs[0], SIGNS[0], Z_SHOTS + EXTRA_SHOTS)
    fits = {}
    for prior, (gram, dim) in grams.items():
        selected_gram = gram[PAIR_COORDS[:, :, None], PAIR_COORDS[:, None, :]]
        cross = (gram @ g)[PAIR_COORDS]
        z_gram = gram[np.ix_(COORDS[0], COORDS[0])]
        for energy in ENERGIES:
            scale = energy / dim
            rhs = scale * cross
            weights = np.linalg.solve(noise + scale * selected_gram, rhs[..., None])[..., 0]
            scores = np.einsum("bi,bi->b", rhs, weights)
            basis = int(np.argmax(scores)) + 1
            z_weights = np.linalg.solve(z_full_cov + scale * z_gram, rhs[0, :m])
            fits[energy, prior] = weights, basis, z_weights
    return fits


def eval_states(x, ck, null, seed, rng_input_id):
    rng = np.random.default_rng([20261205, seed, rng_input_id, 5])
    raw = rng.standard_normal((DRAWS, ck["theta"].numel()))
    null_draws = (raw @ null) @ null.T
    result = {}
    for family, directions in zip(FAMILIES, (null_draws, raw)):
        unit = directions / np.linalg.norm(directions, axis=1)[:, None]
        amps = np.array([0.15] * (DRAWS // 2) + [0.25] * (DRAWS // 2))
        assert np.allclose(np.linalg.norm(unit * amps[:, None], axis=1), amps)
        states = []
        theta = ck["theta"].double()
        with torch.no_grad():
            for delta in unit * amps[:, None]:
                state = geometry.simulate_final_state(x, theta + torch.from_numpy(delta.reshape(theta.shape)), 8,
                                                      int(ck["layer"]), ck["ring_pairs"]).reshape(D, -1).numpy()
                states.append(state @ state.conj().T)
        result[family] = np.stack(states)
    return result


def shot_features(states, clean_probs, bases, seed, rng_input_id, family_id):
    ordered = sorted(bases)
    probs = batch_probabilities(states, ROTATIONS[ordered])
    features = {}
    for i, basis in enumerate(ordered):
        budget = Z_SHOTS if basis == 0 else EXTRA_SHOTS
        rng = np.random.default_rng([20261205, seed, rng_input_id, family_id, basis, budget])
        frequencies = np.stack([rng.multinomial(budget, p) for p in probs[:, i]]) / budget
        features[basis, budget] = (frequencies - clean_probs[basis]) @ SIGNS[basis]
    total = Z_SHOTS + EXTRA_SHOTS
    rng = np.random.default_rng([20261205, seed, rng_input_id, family_id, 0, total])
    frequencies = np.stack([rng.multinomial(total, p) for p in probs[:, 0]]) / total
    features[0, total] = (frequencies - clean_probs[0]) @ SIGNS[0]
    return features


def run_seed(inputs, seed, replication):
    ck = geometry.load_frozen_model(inputs, "bloodmnist", seed)
    rows = []
    checks = []
    for input_id, (group, idx, x_np) in enumerate(held_out_inputs(inputs, seed, ck, replication)):
        rng_input_id = (input_id + 24) if replication else input_id
        x = torch.from_numpy(x_np[None])
        psi, dpsi = geometry.state_and_jacobian_clean(x, ck["theta"], 8, int(ck["layer"]), ck["ring_pairs"])
        rho, jac = geometry.reduced_rho_and_jac(psi, dpsi, 8, N_A)
        jc = geometry.pauli_coefficients(np.moveaxis(jac, -1, 0), POOL.all_matrices).T
        u, s, _ = np.linalg.svd(jc, full_matrices=False)
        E = u[:, :geometry.svd_rank(s, 1e-8)]
        Jz = jc[COORDS[0]]
        _, a, v = np.linalg.svd(Jz, full_matrices=True)
        null = v.T[:, geometry.svd_rank(a, 1e-6):]
        assert np.linalg.norm(Jz @ null) < 1e-6 * np.linalg.norm(Jz)
        grad = geometry.pauli_coefficients(-geometry.hermitian_log(rho), POOL.all_matrices)
        _, e_s, e_v = np.linalg.svd(E[COORDS[0]], full_matrices=True)
        m0 = E @ e_v.T[:, geometry.svd_rank(e_s, 1e-6):]
        greedy = CBM.select_bases_diagnostic_model(E, m0, grad, 1)[0] + 1
        clean_probs = batch_probabilities(rho[None], ROTATIONS)[0]
        clean_expect = np.einsum("bi,bij->bj", clean_probs, SIGNS)
        expected = geometry.pauli_coefficients(rho, POOL.all_matrices)[COORDS]
        assert np.max(np.abs(clean_expect - expected)) < 1e-8, "Measurement bit order or normalization mismatch"
        grams, support_rank = priors_for_reference(rho, E)
        designs = fit_designs(grams, grad, clean_probs)
        bases = {0, greedy} | {bundle[1] for bundle in designs.values()}
        clean_entropy = geometry.von_neumann_entropy(rho)
        family_states = eval_states(x, ck, null, seed, rng_input_id)

        for family_id, (family, states) in enumerate(family_states.items()):
            truth = np.array([geometry.von_neumann_entropy(state) - clean_entropy for state in states])
            features = shot_features(states, clean_probs, bases, seed, rng_input_id, family_id)
            for energy in ENERGIES:
                arms = list(EN_PAIRS) if energy == ENERGIES[0] else [("circuit", "circuit"), ("support", "circuit")]
                estimates = []
                for select, estimate in arms:
                    _, basis, _ = designs[energy, select]
                    weights = designs[energy, estimate][0][basis - 1]
                    raw = np.column_stack([features[0, Z_SHOTS], features[basis, EXTRA_SHOTS]])
                    estimates.append((select, estimate, basis, raw @ weights))
                if energy == ENERGIES[0]:
                    z_features = features[0, Z_SHOTS + EXTRA_SHOTS]
                    for estimate in PRIORS:
                        estimates.append(("z_only", estimate, 0, z_features @ designs[energy, estimate][2]))
                    raw = np.column_stack([features[0, Z_SHOTS], features[greedy, EXTRA_SHOTS]])
                    estimates.append(("greedy", "circuit", greedy, raw @ designs[energy, "circuit"][0][greedy - 1]))
                    estimates.append(("zero", "zero", -1, np.zeros_like(truth)))
                for selector, decoder, basis, prediction in estimates:
                    for draw, (actual, pred) in enumerate(zip(truth, prediction)):
                        rows.append(dict(seed=seed, group=group, input_index=idx, family=family, energy=energy,
                                         selector=selector, decoder=decoder, basis=basis, draw=draw,
                                         theta_norm=0.15 if draw < DRAWS // 2 else 0.25,
                                         entropy_shift=actual, estimate=pred))
            checks.append(dict(seed=seed, group=group, input_index=idx, family=family,
                               circuit_rank=E.shape[1], state_rank=support_rank,
                               mean_abs_entropy_shift=float(np.abs(truth).mean())))
    return pd.DataFrame(rows), pd.DataFrame(checks)


def paired_stats(delta):
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[delta != 0]
    ranks = rankdata(np.abs(nonzero))
    obs = ranks[nonzero > 0].sum()
    if len(nonzero):
        total = np.asarray(list(product([0, 1], repeat=len(nonzero)))) @ ranks
        p = float((total >= obs - 1e-12).mean())
    else:
        p = 1.0
    rng = np.random.default_rng(20261205)
    boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(gain=delta.mean(), wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                n=len(delta), p_one_sided=p, ci_low=lo, ci_high=hi)


def summarize(out, seeds):
    raw = pd.concat([pd.read_csv(out / f"seed_{seed}.csv") for seed in seeds], ignore_index=True)
    expected_count = len(seeds) * 4 * len(FAMILIES) * DRAWS * (14 + 2 + 2)
    assert len(raw) == expected_count and not raw.isna().any().any()
    check = raw.groupby(["seed", "group", "input_index", "family", "draw"])
    assert check.entropy_shift.nunique().eq(1).all()
    assert check.theta_norm.nunique().eq(1).all()
    raw["sse"] = (raw.estimate - raw.entropy_shift) ** 2
    raw["truth2"] = raw.entropy_shift ** 2
    group = raw.groupby(["seed", "family", "energy", "selector", "decoder"])[["sse", "truth2"]].sum().reset_index()
    group["relative_rmse"] = np.sqrt(group.sse / group.truth2)
    group.to_csv(out / "seed_summary.csv", index=False)
    summary = []
    for (family, energy), subset in group.groupby(["family", "energy"]):
        arms = subset.pivot(index="seed",columns=["selector","decoder"],values="relative_rmse")
        focus = arms["circuit","circuit"]
        for selector, decoder in arms.columns:
            baseline = arms[selector,decoder]
            stats = paired_stats(baseline-focus)
            summary.append(dict(family=family, energy=energy, selector=selector, decoder=decoder,
                                error_baseline=baseline.mean(), error_circuit=focus.mean(), **stats))
    table = pd.DataFrame(summary)
    table.to_csv(out / "paired_comparisons.csv", index=False)
    print(table[(table.energy == 0.001) & (table.decoder == "circuit")].to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Unified-cohort input root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Evaluate only the specified seed")
    parser.add_argument("--replication", action="store_true", help="Use the second held-out input set")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    seeds = (args.seed,) if args.seed is not None else SEEDS
    for seed in seeds:
        raw, checks = run_seed(args.inputs, seed, args.replication)
        for name, table in ((f"seed_{seed}.csv", raw), (f"checks_{seed}.csv", checks)):
            partial = out / f".{name}.tmp"
            table.to_csv(partial, index=False)
            partial.replace(out / name)
        print(f"Evaluated seed {seed} of {len(seeds)} scheduled seed(s)", flush=True)
    summarize(out,seeds)


if __name__ == "__main__":
    main()
