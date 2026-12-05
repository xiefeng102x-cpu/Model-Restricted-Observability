# Experiment guide

All commands are run from the repository root. `python -m mro` lists the workflows.

## Numerical reconstruction

`python -m mro summary --data PATH --output results/summary` takes the five CSVs from the numerical archive.

| Input | Output |
| --- | --- |
| `heldout_table1_estimates.csv` | `table1_seed_errors.csv` and `table1_summary.csv` |
| `four_qubit_jacobian_singular_values.csv` | `figS1_jacobian_spectra.pdf` and `figS1_spectrum_summary.csv` |
| `heldout_matched_risk_estimates.csv` | `matched_risk_summary.csv`, including all three prior variances |
| `finite_displacement_draws.csv` | `finite_displacement_summary.csv` |
| `mnist_boundary_records.csv` | `mnist_boundary_summary.csv` |

The companion archive's `SHA256SUMS` is relative to the extraction directory. On systems with `sha256sum`, run `sha256sum -c SHA256SUMS` from that directory before reconstruction.

## Frozen classifier simulations

These workflows use CPU simulation and seeds 42–51. Install `requirements-simulation.txt`. The input root must contain the matching `checkpoints/{dataset}_seed{seed}.pt` files and `data_splits/{dataset}_seed{seed}_splits.npz` files. The held-out study uses BloodMNIST. The support-saturation check uses MNIST. Use paired files from the same frozen cohort so the parameters and feature coordinates agree.

```bash
python -m mro heldout --inputs path/to/classifier-inputs --output results/heldout/outputs
python -m mro heldout --inputs path/to/classifier-inputs --output results/heldout/replication --replication
python -m mro finite-displacement --inputs path/to/classifier-inputs --archived results/heldout --output results/diagnostics
python -m mro mnist-boundary --inputs path/to/classifier-inputs --output results/diagnostics
```

The first two commands write per-seed estimates and paired comparisons for the two held-out input sets. The finite-displacement check reads the per-seed files produced by both held-out runs. The MNIST check writes `mnist_boundary_records.csv` independently. Add `--seed 42` to each command for a one-seed run. In the held-out workflow the `--replication` flag selects the second input set, using the same measurement budget.

## Registered measurement experiments

`python -m mro experiment NUMBER --inputs PATH --output PATH` runs an experiment and writes CSV outputs. The defaults are `data/` and `results/` at the repository root. Each workflow expects the specified inputs from its experiment protocol.

| ID | Analysis | Input |
| --- | --- | --- |
| 24 | VQE tangent-space observability | VQE checkpoints |
| 25 | Model-guided and ambient Pauli selection | BloodMNIST reduced states and Jacobians |
| 32 | Observability before and after a prescribed state change | BloodMNIST reduced states and Jacobians |
| 33 | Pilot-based measurement recalibration | BloodMNIST reduced states and Jacobians and output of 32 |
| 34 | MNIST fixed-reference comparison | MNIST state records and the oracle CSV |
| 39 | Geometry-mismatch ablation | BloodMNIST reduced states and Jacobians |
| 40 | Candidate-pool restriction | BloodMNIST reduced states and Jacobians |
| 41 | Recovery ceiling | BloodMNIST reduced states and Jacobians and output of 39 |
| 42 | Supplemental measurement budget | BloodMNIST reduced states and Jacobians |
| 44 | Shadow-pilot comparison | BloodMNIST reduced states and Jacobians |
| 46 | Linear entropy diagnostic | BloodMNIST reduced states and Jacobians |
| 50 | Rényi-2 and fixed linear diagnostics | BloodMNIST reduced states and Jacobians |
| 52 | Normalized measurement-completion score | BloodMNIST reduced states and Jacobians |
| 53 | Grouped-Pauli baseline | BloodMNIST reduced states and Jacobians |

The measurement input root contains:

- `checkpoints/mvp133_frozen_rep_cluster_n6_seed{seed}.pt` and `checkpoints/mvp133_frozen_rep_midtrain_cluster_n6_seed{seed}.pt`, seeds 0–9.
- `manifold_artifacts/bloodmnist_seed{seed}_{before,after}.npz`, seeds 42–51.
- `saved_states/mnist_seed{seed}.npz`, seeds 42–51, and `qmlreal_oracle_truth.csv`.

Run experiment 32 before 33, and experiment 39 before 41, using the same output directory in each pair.

```bash
python -m mro experiment 25 --inputs path/to/measurement-inputs --output results/measurement
python -m mro experiment 39 --inputs path/to/measurement-inputs --output results/measurement
python -m mro experiment 41 --inputs path/to/measurement-inputs --output results/measurement
python -m mro check --inputs path/to/measurement-inputs
```

In experiments 44 and 53, the direct per-Pauli protocol allocates zero shots per setting at a 100-shot pilot across 255 nonidentity settings. The direct-recovery entry is N/A at that budget. The shadow method and, where included, the grouped method still run at 100 shots.

## Quantitative case-study figures

```bash
python -m mro figures --data path/to/case-study-tables --output results/figures
```

This produces PDF and PNG plots for cohort homogeneity and budgeted completion, basis-constrained readout, shadow crossover, reference inputs and projector stability, and the two-subsystem and hardware case study. Install `requirements-simulation.txt` for pandas. The inputs are the following recorded CSVs.

- `exp1_matched_subsystems_and_scaling.csv`
- `exp2_budgeted_completion_finiteshot.csv`
- `exp3a_basis_constrained_incomplete_readout.csv`
- `exp3b_shot_limited_shadow_crossover.csv`
- `exp4_multi_input_canary_closure.csv`
- `exp5a_theorem3_regime_sweep.csv`
- `exp5b_two_patch_antievade.csv`
- `exp6_ibm_hardware_validation_bitorder_corrected.csv`

