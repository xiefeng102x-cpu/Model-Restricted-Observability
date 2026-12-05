# Archived measurement experiments

These files reproduce the earlier measurement-analysis route. The classifier comparisons in this directory use seeds 42–51 from that historical cohort. The VQE comparison uses ten paired checkpoints. The current manuscript's measurement-completion workflow is in [reproduction/](../reproduction/README.md).

## Inputs

Set MRO_LEGACY_INPUTS to a directory with the following structure. Use the matching archived inputs for these experiments.

    checkpoints/
        mvp133_frozen_rep_cluster_n6_seed0.pt
        mvp133_frozen_rep_midtrain_cluster_n6_seed0.pt
        ... both checkpoint stages for seeds 0–9
    manifold_artifacts/
        bloodmnist_seed42_before.npz
        bloodmnist_seed42_after.npz
        ... both stages for seeds 42–51
    saved_states/
        mnist_seed42.npz
        ... seeds 42–51
    qmlreal_oracle_truth.csv

MRO_LEGACY_RESULTS selects the output folder. The defaults are legacy/data and legacy/results for the input and output roots, respectively. Input arrays and checkpoints are distributed separately.

## Example commands

From the repository root in PowerShell:

    python -m pip install -r legacy/requirements.txt
    $env:MRO_LEGACY_INPUTS = "path/to/historical-inputs"
    $env:MRO_LEGACY_RESULTS = "path/to/legacy-results"
    python legacy/run_experiment24_mvp133_vqe_R_manifold.py
    python legacy/run_experiment25_manifold_aware_completion.py
    python legacy/run_experiment39_ablation_geometry_mismatch.py
    python legacy/run_experiment41_ceiling_predictability_check.py

Run experiment 32 before 33, and experiment 39 before 41. The second experiment in each pair reads the first experiment's output CSV. Experiment 25 consumes previously computed reduced states and Jacobians. Experiment 24 computes the Jacobians from the frozen VQE parameters.

## Results

The validated experiment entries reproduce the historical tables with the matching inputs:

| Experiment | Analysis |
| --- | --- |
| 24 | VQE tangent-space observability |
| 25 | Model-guided and ambient Pauli selection |
| 32, 33 | Completion before and after the prescribed state change and measurement recalibration |
| 34 | MNIST fixed-reference comparison |
| 39, 40, 41 | Geometry mismatch, candidate restriction, and the recovery ceiling |
| 42, 44 | Measurement budgets and shadow measurements |
| 46, 50 | Linear entropy, Rényi-2, and a fixed linear diagnostic |
| 52 | Normalized measurement-completion score |
| 53 | Grouped-Pauli baseline |

The runs were checked with Python 3.13.2, NumPy 2.3.2, SciPy 1.16.1, and PyTorch 2.7.1. These tables use the earlier input selection and measurement protocols.

In experiments 44 and 53, a 100-shot budget gives zero shots per setting for direct per-Pauli tomography because there are 255 nonidentity settings. That direct arm now reports N/A at this budget. The shadow and grouped arms still run at 100 shots, and the direct arm runs at higher budgets. The archived tables retain their original values.
