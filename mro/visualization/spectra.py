"""Load the archived Jacobian singular values and regenerate Figure S1."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.7,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_MOD = "#0072B2"
C_AMB = "#D55E00"
C_IC  = "#009E73"
C_GLD = "#E69F00"
PDF_META = {"Author": "", "Creator": "Matplotlib", "Producer": "Matplotlib"}

DEFAULT_CUTOFF = 1e-8
FLOOR = 1e-18
SUBSYSTEM_SIZE = 4
COHORTS = {
    "mnist": ("MNIST", C_AMB, "--"),
    "bloodmnist": ("BloodMNIST", C_MOD, "-"),
    "vqe_midtrain": ("VQE mid-training", C_IC, "-"),
    "vqe_converged": ("VQE converged", C_GLD, "--"),
}

def plot(path, spectra):
    labels = (("mnist", "bloodmnist"), ("vqe_midtrain", "vqe_converged"))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), sharey=True, layout="constrained")
    for ax, names, title, xmax, xticks in zip(
        axes, labels, ("(a) Classifiers", "(b) Variational eigensolver"), (128, 72),
        ([1, 20, 40, 60, 80, 100, 120], [1, 15, 30, 45, 60, 72]),
    ):
        for name in names:
            lab, color, linestyle = COHORTS[name]
            values = np.stack(list(spectra[name].values()))
            normalized = np.maximum(values / values[:, :1], FLOOR)
            index = np.arange(1, values.shape[1] + 1)
            ax.fill_between(index, normalized.min(axis=0), normalized.max(axis=0),
                            color=color, linewidth=0, alpha=0.19, zorder=1)
            ax.plot(index, np.median(normalized, axis=0), color=color, linestyle=linestyle,
                    linewidth=1.6, label=lab, zorder=3)
        ax.axhline(DEFAULT_CUTOFF, color="#636975", linewidth=0.9, linestyle=(0, (2, 2)), zorder=2)
        ax.set(xscale="linear", yscale="log", ylim=(FLOOR / 1.5, 2), xlim=(1, xmax),
               xticks=xticks, yticks=10.0 ** np.array([0, -4, -8, -12, -16]),
               xlabel="Singular-value index", title=title)
        ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#dadde2",
                  labelspacing=0.36, borderpad=0.48)
    axes[0].set_ylabel(r"Relative singular value $\sigma_i/\sigma_1$")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata=PDF_META, bbox_inches="tight")
    plt.close(fig)

def recreate_spectrum(path, output):
    records = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["system"], int(row["seed"]))
            index = int(row["singular_value_index"])
            if int(row["n_a"]) != SUBSYSTEM_SIZE or index in records[key]:
                raise ValueError(f"Malformed singular-value row: {row}")
            records[key][index] = float(row["sigma"]), float(row["sigma_over_sigma_1"])
    cohort_seeds = {
        "mnist": range(42, 52), "bloodmnist": range(42, 52),
        "vqe_midtrain": range(10), "vqe_converged": range(10),
    }
    if set(records) != {(name, seed) for name, seeds in cohort_seeds.items() for seed in seeds}:
        raise ValueError("Missing or unexpected spectral cohort or seed")

    spectra = {name: {} for name in COHORTS}
    for (name, seed), spectrum in sorted(records.items()):
        if set(spectrum) != set(range(1, len(spectrum) + 1)):
            raise ValueError(f"Missing singular-value indices for {name}, seed {seed}")
        values, normalized = np.array([spectrum[i] for i in sorted(spectrum)]).T
        if not (np.isfinite(values).all() and values[0] > 0
                and np.all(np.diff(values) <= 0) and values[-1] >= 0
                and np.allclose(values / values[0], normalized, rtol=1e-14, atol=0)):
            raise ValueError(f"Inconsistent singular values for {name}, seed {seed}")
        spectra[name][seed] = values

    with (output / "figS1_spectrum_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("system", "singular_value_index", "median", "minimum", "maximum"))
        for name, cohort in spectra.items():
            values = np.stack(list(cohort.values()))
            relative = values / values[:, :1]
            envelope = np.stack((np.median(relative, axis=0), relative.min(axis=0), relative.max(axis=0)))
            writer.writerows((name, index, *point) for index, point in enumerate(envelope.T, 1))
    plot(output / "figS1_jacobian_spectra.pdf", spectra)
