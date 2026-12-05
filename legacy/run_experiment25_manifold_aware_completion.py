"""Historical experiment 25. Compare observable selection on frozen reference states and Jacobians."""
import argparse
from pathlib import Path
import csv
import time

import numpy as np

from candidates.pauli_pool import build_pool
from legacy_paths import ARTIFACTS_DIR, INPUT_ROOT, RESULTS_DIR
from manifold.restricted_observability import compute_R_manifold

ORACLE_CSV = INPUT_ROOT / "qmlreal_oracle_truth.csv"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
STAGES = ["before", "after"]
DATASET = "bloodmnist"
N_A = 4


def _load_ambient_oracle():
    with open(ORACLE_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["state_id"]: r for r in rows}


def run(smoke: bool):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "manifold_aware_completion.csv"

    ambient = _load_ambient_oracle()
    pool = build_pool(N_A)
    seeds = SEEDS[:1] if smoke else SEEDS

    rows = []
    t0 = time.time()
    for seed in seeds:
        for stage in STAGES:
            state_id = f"{DATASET}_seed{seed}_{stage}"
            with np.load(ARTIFACTS_DIR / f"{state_id}.npz") as saved:
                rho_A, jac = saved["rho_A"], saved["jac"]
            res = compute_R_manifold(rho_A, jac, pool)

            score_C = res.exact_score[pool.offdiag_idx]
            order_C = np.argsort(-score_C)
            j_star_C = int(order_C[0])
            margin_C = float(score_C[order_C[0]] - score_C[order_C[1]]) if len(order_C) > 1 else float("nan")

            amb = ambient[state_id]
            j_star_ambient = int(amb["oracle_j_star"])
            agree = j_star_C == j_star_ambient

            row = dict(
                state_id=state_id, seed=seed, stage=stage,
                R_manifold=res.R_manifold, gamma_D=res.gamma_D, gamma_D_C=res.gamma_D_C,
                j_star_C=j_star_C, j_star_C_pauli=pool.offdiag_labels[j_star_C], margin_C=margin_C,
                j_star_ambient=j_star_ambient, j_star_ambient_pauli=amb["oracle_pauli_string"],
                margin_ambient=float(amb["oracle_margin"]),
                agree=agree,
            )
            rows.append(row)
            print(f"[{len(rows)}/{len(seeds)*len(STAGES)}] {state_id}: R_manifold={res.R_manifold:.4f} "
                  f"j*_C={pool.offdiag_labels[j_star_C]} (margin={margin_C:.4f}) vs "
                  f"j*_ambient={amb['oracle_pauli_string']} (margin={float(amb['oracle_margin']):.4f}) "
                  f"-> {'AGREE' if agree else 'DISAGREE'}", flush=True)
            _write_csv(out_path, rows)

    n_agree = sum(1 for r in rows if r["agree"])
    print(f"\nDone. {len(rows)} rows written to {out_path} ({time.time()-t0:.0f}s total).")
    print(f"Manifold-aware j*_C vs ambient j*: agree {n_agree}/{len(rows)}.")
    return rows


def _write_csv(path: Path, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(smoke=args.smoke)
