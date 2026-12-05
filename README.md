# Model-Restricted Observability and Measurement Completion in Quantum Learning Systems

Code for studying which changes to a reduced quantum state a fixed measurement record can observe, and for selecting supplemental measurements using the local geometry of the circuit. The project covers BloodMNIST, MNIST, and VQE examples, with simulation and analysis of recorded experiments.

**Correspondence** [xiefeng102x@gmail.com](mailto:xiefeng102x@gmail.com)

## Repository structure

| Directory | Contents |
| --- | --- |
| `mro/models/` | Classifier and VQE simulation, reduced states, and parameter Jacobians |
| `mro/measurement/` | Restricted observability, Pauli candidates, measurement selection, and direct, shadow, and grouped measurement simulation |
| `mro/experiments/` | Registered measurement and diagnostic experiments |
| `mro/analysis/` | Held-out error, paired statistics, and supplementary control summaries |
| `mro/visualization/` | Jacobian spectra and quantitative case-study plots |
| `mro/runners/` | Figure and table reconstruction, simulation replay, and geometry checks |

## Quick start

Run the commands from the repository root. Python 3.13.2 was used for verification.

```bash
python -m pip install -r requirements.txt
python -m mro --help
python -m mro check
```

Extract the companion `QST_Key_Results_Reproduction.zip` archive and point the summary workflow to its `data` directory.

```bash
python -m mro summary --data path/to/extracted-archive/data --output results/summary
```

The command rebuilds Table 1, Figure S1, and the supplementary summaries for the matched-risk comparison, prior sensitivity, finite displacement, and the MNIST boundary check. The archive includes the numerical inputs and their SHA-256 checksums.

For circuit simulation and the registered experiments, install the additional dependencies and follow the [experiment guide](EXPERIMENT_GUIDE.md).

```bash
python -m pip install -r requirements-simulation.txt
python -m mro experiment --help
```

The experiment guide documents the required input files, how to replay the two held-out input sets and boundary checks, and how to generate plots from the recorded case-study tables. Supply recorded tables, reduced-state artifacts, or matching model checkpoints and feature splits as specified for each workflow.

