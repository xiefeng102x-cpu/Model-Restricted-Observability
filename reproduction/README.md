# Measurement-completion reproduction

This directory contains the revised analysis for held-out measurement selection, fixed-record entropy estimation, and the associated controls.

## Rebuild from recorded numerical inputs

Extract the companion numerical archive and point both commands at its data directory. Run the following from the repository root.

    python -m pip install -r reproduction/requirements.txt
    python -E reproduction/reproduce.py --data "path/to/extracted-archive/data" --output "results/reproduction"
    python -E reproduction/reproduce_controls.py --data "path/to/extracted-archive/data" --output "results/reproduction"

The first Python script rebuilds Table 1 and Figure S1. The second writes the matched-risk comparisons at three prior variances, finite-displacement entropy and all-Z readout diagnostics, and the MNIST support-saturation comparison. Input file names and checksums are listed in the companion archive.

## Rerun from frozen classifier inputs

Use the unified classifier cohort with checkpoints and preprocessed splits in checkpoints/ and data_splits/ under the same input root. The scripts load the current unified cohort and validate its architecture and seed. Supply matching split and checkpoint files from the same source. Numerical input records and model checkpoints are distributed separately.

Install the circuit dependencies and run the two BloodMNIST input sets from the repository root.

    python -m pip install -r reproduction/requirements-replay.txt
    python -E reproduction/run_heldout_risk.py --inputs "path/to/unified-inputs" --output "results/revision/outputs"
    python -E reproduction/run_heldout_risk.py --inputs "path/to/unified-inputs" --output "results/revision/replication" --replication

Then run the finite-displacement and MNIST boundary checks. The finite-displacement program checks the simulated target entropy shifts against the per-seed records from both runs.

    python -E reproduction/replay_finite_displacement.py --inputs "path/to/unified-inputs" --archived "results/revision" --output "results/revision/diagnostics"
    python -E reproduction/replay_mnist_boundary.py --inputs "path/to/unified-inputs" --output "results/revision/diagnostics"

Add --seed 42 to the replay commands for a single-seed check. The environment used for verification was Python 3.13.2, PyTorch 2.7.1, NumPy 2.3.2, pandas 2.3.1, SciPy 1.16.1, and scikit-learn 1.7.1. The commands evaluate frozen circuits locally.
