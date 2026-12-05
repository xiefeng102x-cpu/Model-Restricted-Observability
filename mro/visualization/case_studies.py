"""Render the five quantitative figure sets from recorded result tables."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean publication typography & Okabe-Ito colorblind-safe palette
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

C_MOD = "#0072B2"   # Deep Blue (Model-Restricted / Shadow+N_CM)
C_AMB = "#D55E00"   # Vermilion (Ambient Gradient / Shadow Raw)
C_RND = "#7F7F7F"   # Neutral Gray (Random / Task-Z)
C_IC  = "#009E73"   # Bluish Green (Full IC Pilot / VQE)
C_PUR = "#CC79A7"   # Reddish Purple (MNIST / Highlight)
C_GLD = "#E69F00"   # Amber/Gold

PDF_META = {"Author": "", "Creator": "Matplotlib", "Producer": "Matplotlib"}


def save_fig(fig: plt.Figure, stem: str, output: Path):
    pdf_p = output / f"{stem}.pdf"
    png_p = output / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", metadata=PDF_META)
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p.name}")


def legend_below(ax, *args, columns=1, drop=0.25, fontsize=8.5):
    """Keep the legend below the tick and axis labels."""
    ax.legend(
        *args, loc="upper center", bbox_to_anchor=(0.5, -drop),
        ncols=columns, frameon=False, borderaxespad=0, fontsize=fontsize,
        columnspacing=0.9, handletextpad=0.4, labelspacing=0.35,
    )


def make_fig2(data: Path, output: Path):
    df1 = pd.read_csv(data / "exp1_matched_subsystems_and_scaling.csv")
    df2 = pd.read_csv(data / "exp2_budgeted_completion_finiteshot.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Per-seed accuracy and blind sensitivity
    axa = axes[0]
    b4 = df1[(df1["system"] == "bloodmnist") & (df1["stage"] == "before") & (df1["n_a"] == 4)].sort_values("seed")
    seeds = b4["seed"].values
    axa.bar(np.arange(len(seeds)) - 0.17, b4["held_out_acc"].values, width=0.34, color=C_MOD, alpha=0.85, label="Held-out accuracy")
    axa.bar(np.arange(len(seeds)) + 0.17, b4["R_manifold"].values, width=0.34, color=C_AMB, alpha=0.85, label=r"$R_{\mathrm{manifold}}$ ($n_a=4$)")
    axa.set_xticks(np.arange(len(seeds)))
    axa.set_xticklabels([str(s) for s in seeds])
    axa.set_xlabel("Independent training seed")
    axa.set_ylabel("Metric value")
    axa.set_ylim(0, 1.08)
    legend_below(axa, columns=2)
    axa.set_title("(a) BloodMNIST Across Seeds", fontweight="bold", pad=8)

    # Panel (b): First-order blind-gradient closure vs supplemental Pauli count k (BloodMNIST n_a=5 & MNIST n_a=4)
    axb = axes[1]
    for ds, na, ls_style, mk, lbl_p in [("bloodmnist", 5, "-", "o", "BloodMNIST"),
                                        ("mnist", 4, "--", "s", "MNIST")]:
        sub = df2[(df2["dataset"] == ds) & (df2["n_a"] == na) & (df2["N_supp"] == 0)]
        metrics = sub.groupby("k")[["closed_model", "closed_ambient"]]
        avg, sem = metrics.mean() * 100, metrics.sem() * 100
        axb.errorbar(avg.index, avg["closed_model"], yerr=sem["closed_model"], ls=ls_style,
                     marker=mk, color=C_MOD, lw=1.9, ms=5, capsize=2, elinewidth=0.85, label=f"{lbl_p}: model")
        axb.errorbar(avg.index, avg["closed_ambient"], yerr=sem["closed_ambient"], ls=ls_style,
                     marker=mk, color=C_AMB, lw=1.6, ms=4.5, capsize=2, elinewidth=0.85, label=f"{lbl_p}: ambient")
    axb.set_xlabel(r"Supplemental Pauli observables $k$ (log scale)")
    axb.set_ylabel("Blind diagnostic gradient closed (%)")
    axb.set_ylim(0, 106)
    legend_below(axb, columns=2)
    axb.set_title(r"(b) Sub-Tomographic $k$-Pauli Closure", fontweight="bold", pad=8)

    # Panel (c): Finite-shot entropy estimation error (MNIST n_a=4 & BloodMNIST n_a=5, N_supp=80k)
    axc = axes[2]
    sub_m = df2[(df2["dataset"] == "mnist") & (df2["n_a"] == 4) & (df2["N_supp"] == 80000)]
    mnist = sub_m.groupby("k")[["rel_err_model_ridge", "rel_err_amb_ridge", "rel_err_rnd_ridge"]]
    ag_m, sem_m = mnist.mean(), mnist.sem()
    axc.errorbar(ag_m.index, ag_m["rel_err_model_ridge"], yerr=sem_m["rel_err_model_ridge"], fmt="-o", capsize=2, elinewidth=0.85, color=C_MOD, lw=2.0, ms=5.2, label=r"MNIST: model")
    axc.errorbar(ag_m.index, ag_m["rel_err_amb_ridge"], yerr=sem_m["rel_err_amb_ridge"], fmt="-s", capsize=2, elinewidth=0.85, color=C_AMB, lw=1.7, ms=4.8, label=r"MNIST: ambient")
    axc.errorbar(ag_m.index, ag_m["rel_err_rnd_ridge"], yerr=sem_m["rel_err_rnd_ridge"], fmt=":^", capsize=2, elinewidth=0.85, color=C_RND, lw=1.5, ms=4.5, label=r"MNIST: random")

    sub_b5 = df2[(df2["dataset"] == "bloodmnist") & (df2["n_a"] == 5) & (df2["N_supp"] == 80000)]
    blood = sub_b5.groupby("k")[["rel_err_model_ridge", "rel_err_amb_ridge"]]
    ag_b5, sem_b5 = blood.mean(), blood.sem()
    axc.errorbar(ag_b5.index, ag_b5["rel_err_model_ridge"], yerr=sem_b5["rel_err_model_ridge"], fmt="--o", capsize=2, elinewidth=0.85, color="#1D4ED8", lw=1.6, ms=4.5, alpha=0.85, label=r"BloodMNIST: model")
    axc.errorbar(ag_b5.index, ag_b5["rel_err_amb_ridge"], yerr=sem_b5["rel_err_amb_ridge"], fmt="--s", capsize=2, elinewidth=0.85, color="#EA580C", lw=1.4, ms=4.2, alpha=0.85, label=r"BloodMNIST: ambient")

    axc.set_xlabel(r"Supplemental Pauli observables $k$ (log scale)")
    axc.set_ylabel(r"Finite-shot $\Delta S$ relative error")
    axc.set_ylim(0.35, 1.07)
    legend_below(axc, columns=2)
    axc.set_title(r"(c) Finite-Shot $\Delta S$ Estimation", fontweight="bold", pad=8)

    ticks = np.sort(df2["k"].unique())
    for ax in (axb, axc):
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(k) for k in ticks])
        ax.tick_params(axis="x", which="minor", bottom=False)

    save_fig(fig, "fig2_cohort_homogeneity_and_budgeted_completion", output)


def make_fig3(data: Path, output: Path):
    df3a = pd.read_csv(data / "exp3a_basis_constrained_incomplete_readout.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    fig.subplots_adjust(wspace=0.29)

    # Panel (a): BloodMNIST n_a=5 Closure under M_bases in {1,2,3,4,6} / 242
    axa = axes[0]
    sub5 = df3a[(df3a["dataset"] == "bloodmnist") & (df3a["n_a"] == 5)]
    basis5 = sub5.groupby("m_bases")[[
        "closed_model", "closed_ambient", "closed_random",
        "rel_err_model", "rel_err_ambient", "rel_err_random",
    ]]
    mean5, sem5 = basis5.mean(), basis5.sem()

    axa.errorbar(mean5.index, mean5["closed_model"] * 100, yerr=sem5["closed_model"] * 100, fmt="-o", capsize=2, elinewidth=0.85, color=C_MOD, lw=2.1, ms=5.8, label="Model")
    axa.errorbar(mean5.index, mean5["closed_ambient"] * 100, yerr=sem5["closed_ambient"] * 100, fmt="--s", capsize=2, elinewidth=0.85, color=C_AMB, lw=1.8, ms=8.0,
             markerfacecolor="none", markeredgewidth=1.2, label="Ambient")
    axa.errorbar(mean5.index, mean5["closed_random"] * 100, yerr=sem5["closed_random"] * 100, fmt=":^", capsize=2, elinewidth=0.85, color=C_RND, lw=1.6, ms=12,
             markerfacecolor="none", markeredgewidth=1.15, label="Random")
    axa.axvline(4, color=C_MOD, ls=":", lw=1.1, alpha=0.65, zorder=0.5)
    axa.set_xticks([1, 2, 3, 4, 6])
    axa.set_xticklabels(["1\n(0.4%)", "2\n(0.8%)", "3\n(1.2%)", "4\n(1.7%)", "6\n(2.5%)"])
    axa.set_xlabel(r"Allowed non-$Z$ local Pauli bases $M_{\mathrm{bases}}/242$")
    axa.set_ylabel("Blind diagnostic gradient closed (%)")
    axa.set_ylim(0, 108)
    legend_below(axa, columns=3, drop=0.28)
    axa.set_title(r"(a) Basis-Constrained Closure ($n_a=5$)", fontweight="bold", pad=8)

    # Panel (b): Finite-shot RelErr under basis constraint (BloodMNIST n_a=5 & MNIST n_a=4)
    axb = axes[1]
    axb.errorbar(mean5.index, mean5["rel_err_model"], yerr=sem5["rel_err_model"], fmt="-o", capsize=2, elinewidth=0.85, color=C_MOD, lw=2.0, ms=5.5, label=r"BloodMNIST: model")
    axb.errorbar(mean5.index, mean5["rel_err_ambient"], yerr=sem5["rel_err_ambient"], fmt="--s", capsize=2, elinewidth=0.85, color=C_AMB, lw=1.7, ms=5.0, label=r"BloodMNIST: ambient")
    axb.errorbar(mean5.index, mean5["rel_err_random"], yerr=sem5["rel_err_random"], fmt=":^", capsize=2, elinewidth=0.85, color=C_RND, lw=1.5, ms=4.8, label=r"BloodMNIST: random")

    sub_mn = df3a[(df3a["dataset"] == "mnist") & (df3a["n_a"] == 4)]
    basis4_mnist = sub_mn.groupby("m_bases")[["rel_err_model", "rel_err_ambient"]]
    mean4, sem4 = basis4_mnist.mean(), basis4_mnist.sem()
    axb.errorbar(mean4.index, mean4["rel_err_model"], yerr=sem4["rel_err_model"], fmt="-D", capsize=2, elinewidth=0.85, color=C_PUR, lw=2.0, ms=5.0, label=r"MNIST: model")
    axb.errorbar(mean4.index, mean4["rel_err_ambient"], yerr=sem4["rel_err_ambient"], fmt="--D", capsize=2, elinewidth=0.85, color="#C2410C", lw=1.6, ms=4.5, label=r"MNIST: ambient")

    axb.set_xticks([1, 2, 3, 4, 6])
    axb.set_xlabel(r"Allowed non-$Z$ local Pauli bases $M_{\mathrm{bases}}$")
    axb.set_ylabel(r"Finite-shot $\Delta S$ relative error")
    axb.set_ylim(0.40, 1.00)
    legend_below(axb, columns=2, drop=0.28)
    axb.set_title("(b) Basis-Constrained Finite-Shot Error", fontweight="bold", pad=8)

    # Panel (c): Targeted Null-Drift Detection AUC on BloodMNIST n_a=4 (M_bases in {1,2,4,6}/80)
    axc = axes[2]
    sub4 = df3a[(df3a["dataset"] == "bloodmnist") & (df3a["n_a"] == 4)]
    ag4 = sub4.groupby("m_bases").agg(
        am=("diag_shift_auc_model", "mean"), aa=("diag_shift_auc_ambient", "mean"), ar=("diag_shift_auc_random", "mean"),
        sm=("diag_shift_auc_model", "sem"), sa=("diag_shift_auc_ambient", "sem"), sr=("diag_shift_auc_random", "sem"),
    ).reset_index()
    x4 = np.arange(len(ag4))
    axc.bar(x4 - 0.25, ag4["am"], width=0.24, yerr=ag4["sm"], capsize=2.8, color=C_MOD, label="Model")
    axc.bar(x4, ag4["aa"], width=0.24, yerr=ag4["sa"], capsize=2.8, color=C_AMB, label="Ambient")
    axc.bar(x4 + 0.25, ag4["ar"], width=0.24, yerr=ag4["sr"], capsize=2.8, color=C_RND, label="Random")
    axc.set_xticks(x4)
    axc.set_xticklabels([f"{int(m)}/80\n({m/80*100:.1f}%)" for m in ag4["m_bases"]])
    axc.set_xlabel(r"Allowed non-$Z$ local Pauli bases ($n_a=4$)")
    axc.set_ylabel("Targeted null-drift ROC-AUC")
    axc.set_ylim(0, 1.06)
    axc.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    axc.axhline(0.5, color="#777777", ls=":", lw=0.85)
    legend_below(axc, columns=3, drop=0.28)
    axc.set_title(r"(c) Targeted Null-Drift Detection ($n_a=4$)", fontweight="bold", pad=8)

    save_fig(fig, "fig3_basis_constrained_incomplete_readout", output)


def make_fig4(data: Path, output: Path):
    df3b = pd.read_csv(data / "exp3b_shot_limited_shadow_crossover.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    fig.subplots_adjust(wspace=0.28, bottom=0.23)

    panels = [
        ("bloodmnist", 5, "on_manifold_null", r"(a) BloodMNIST $n_a=5$: Task-Null Drift"),
        ("bloodmnist", 5, "off_manifold_zz", r"(b) BloodMNIST $n_a=5$: Off-Manifold $ZZ$"),
        ("vqe_converged", 4, "on_manifold_null", r"(c) Converged VQE $n_a=4$: Null Drift"),
    ]
    for ax, (sys_n, na, fam, ttl) in zip(axes, panels):
        sub = df3b[(df3b["system"] == sys_n) & (df3b["n_a"] == na) & (df3b["family"] == fam)]
        ag = sub.groupby("N_shots").agg(
            m_ncm=("auc_shadow_ncm", "mean"), s_ncm=("auc_shadow_ncm", "sem"),
            m_raw=("auc_shadow_raw", "mean"), s_raw=("auc_shadow_raw", "sem"),
            m_ic=("auc_ic_trace", "mean"), s_ic=("auc_ic_trace", "sem"),
        ).reset_index()

        ax.errorbar(ag["N_shots"], ag["m_ncm"], yerr=ag["s_ncm"], fmt="-o", color=C_MOD, lw=2.1, ms=5.6, capsize=3,
                    label=r"Shadow + $\mathcal{N}_{\mathcal{C},\mathcal{M}}$ projection")
        ax.errorbar(ag["N_shots"], ag["m_raw"], yerr=ag["s_raw"], fmt="--s", color=C_AMB, lw=1.8, ms=7.8,
                    markerfacecolor="none", markeredgewidth=1.2, capsize=3,
                    label="Raw classical shadow (off-diag)")
        ax.errorbar(ag["N_shots"], ag["m_ic"], yerr=ag["s_ic"], fmt=":^", color=C_IC, lw=1.7, ms=5.0, capsize=3,
                    label="Per-Pauli IC baseline (trace)")
        ax.axhline(0.5, color="#888888", ls=":", lw=0.9)
        ax.set_xscale("log")
        budgets = ag["N_shots"].to_numpy()
        ax.set_xticks(budgets, [f"{n / 1000:g}k" for n in budgets])
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_ylabel("Clean vs. perturbed ROC-AUC")
        ax.set_ylim(0.44, 1.04)
        ax.set_title(ttl, fontweight="bold", pad=8)

    fig.supxlabel(r"Requested shot budget $N_{\mathrm{shots}}$ (log scale)", y=0.11, fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.025),
               ncols=3, frameon=False, fontsize=9.0)

    save_fig(fig, "fig4_shadow_crossover_detection", output)


def make_fig5(data: Path, output: Path):
    df4 = pd.read_csv(data / "exp4_multi_input_canary_closure.csv")
    df5a = pd.read_csv(data / "exp5a_theorem3_regime_sweep.csv")
    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(13.2, 3.8))
    fig.subplots_adjust(wspace=0.31)

    inputs = df4.groupby("B")
    dim = inputs["param_null_dim"].median()
    axa.plot(dim.index, dim, "-o", color="#1E293B", lw=2, ms=5)
    axa.set_ylim(0, 130)
    axa.set_yticks([0, 30, 60, 90, 120])
    axa.set_title("(a) Joint Readout Null Dimension", fontweight="bold", pad=8)
    axa.set_ylabel("Parameter-null dimension")

    for k, style, color, size, face in [
        (1, "--s", C_MOD, 5, C_MOD),
        (5, "-.^", C_IC, 8.5, "none"),
    ]:
        series = inputs[f"shared_k{k}_closed"]
        mean, error = series.mean() * 100, series.sem() * 100
        axb.errorbar(mean.index, mean, yerr=error, fmt=style, color=color,
                     ms=size, mfc=face, mew=1.2, lw=1.7, capsize=2.5,
                     label=f"Shared $k={k}$ " + ("Pauli" if k==1 else "Paulis"))
    axb.set_ylim(0, 110)
    axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_ylabel("Remaining blind gradient closed (%)")
    axb.set_title("(b) Shared Pauli Measurements", fontweight="bold", pad=8)
    legend_below(axb, columns=2)

    for ax in (axa, axb):
        ax.set_xlabel(r"Reference inputs $B$")
        ax.set_xticks(dim.index)

    sweep = df5a.groupby("scale")[["eta", "dP_empirical"]]
    med, low, high = sweep.median(), sweep.min(), sweep.max()
    axc.axvspan(1e-4, 1e-3, color="#DCFCE7", alpha=0.55, label=r"All seeds meet $\eta<1$")
    for quantity, style, color, label in [
        ("eta", "-o", C_AMB, r"Precondition $\eta$"),
        ("dP_empirical", "-s", C_MOD, r"Projector drift"),
    ]:
        axc.plot(med.index, med[quantity], style, color=color, lw=1.8, ms=4.4, label=label)
        axc.fill_between(med.index, low[quantity], high[quantity], color=color, alpha=0.16)
    axc.axhline(1.0, color="#777777", ls=":", lw=1.05)
    axc.set_xscale("log")
    axc.set_yscale("log")
    axc.set_xlim(8e-5, 1.3)
    axc.set_xlabel(r"Ring-$ZZ$ phase scale $\alpha$")
    axc.set_ylabel("Magnitude (log scale)")
    axc.set_title("(c) Projector Stability", fontweight="bold", pad=8)
    legend_below(axc, columns=2)

    save_fig(fig, "fig5_canary_and_theorem3_envelope", output)


def make_fig6(data: Path, output: Path):
    df5b = pd.read_csv(data / "exp5b_two_patch_antievade.csv")
    df6 = pd.read_csv(data / "exp6_ibm_hardware_validation_bitorder_corrected.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Paired seed comparison Single-Patch A0 vs Two-Patch {A0, A1}
    axa = axes[0]
    s1 = df5b[df5b["config"] == "single_A0"].sort_values("seed")
    s2 = df5b[df5b["config"] == "two_patch_A0_A1"].sort_values("seed")
    for v1, v2 in zip(s1["auc"].values, s2["auc"].values):
        axa.plot([0, 1], [v1, v2], "-", color="#94A3B8", lw=1.0, alpha=0.8)
    axa.scatter(np.zeros(len(s1)), s1["auc"].values, color=C_RND, s=36, zorder=4)
    axa.scatter(np.ones(len(s2)), s2["auc"].values, color=C_MOD, s=36, zorder=4)
    axa.errorbar([0, 1], [s1["auc"].mean(), s2["auc"].mean()],
                 yerr=[s1["auc"].sem(), s2["auc"].sem()], fmt="D", color="#111827", ms=6.5, capsize=4, zorder=5, label="Mean ± SEM")
    axa.axhline(0.5, color="#888888", ls=":", lw=1.0)
    axa.set_xticks([0, 1])
    axa.set_xticklabels([r"Single patch $A_0$" + "\n" + r"($N=6000$, AUC 0.483)",
                         r"Two-patch $\{A_0,A_1\}$" + "\n" + r"($N_{\mathrm{tot}}=6000$, AUC 0.972)"])
    axa.set_xlim(-0.35, 1.35)
    axa.set_ylim(min(0.30, s1["auc"].min() - 0.035), 1.05)
    axa.set_ylabel("Detection ROC-AUC")
    axa.set_title("(a) Detection With One or Two Subsystems", fontweight="bold", pad=8)
    legend_below(axa, drop=0.27)

    # Panel (b): IBM `ibm_marrakesh` hardware vs simulated entropy shift
    axb = axes[1]
    sub800 = df6[df6["window_shots"] == 800].sort_values("seed")
    x_sim = sub800["D_sim_12800"].values
    y_hw = sub800["D_hw_12800"].values
    lims = [min(x_sim.min(), y_hw.min()) - 0.03, max(x_sim.max(), y_hw.max()) + 0.03]
    axb.plot(lims, lims, "--", color="#64748B", lw=1.2, label="Ideal $y=x$")
    axb.scatter(x_sim, y_hw, color=C_MOD, s=48, zorder=4, label=r"ibm_marrakesh ($N=12800$)")
    label_offsets = {42: (8, 1), 43: (8, -5), 44: (8, -7), 45: (-8, 5), 46: (8, 0)}
    for sd, xv, yv in zip(sub800["seed"].values, x_sim, y_hw):
        dx, dy = label_offsets[sd]
        axb.annotate(f"s{sd}", (xv, yv), textcoords="offset points", xytext=(dx, dy),
                     ha="left" if dx > 0 else "right", va="center", fontsize=8.0)
    axb.set_xlim(lims)
    axb.set_ylim(lims)
    axb.set_xlabel(r"Exact simulated entropy shift $\Delta S_{\mathrm{sim}}$ (nats)")
    axb.set_ylabel(r"Superconducting hardware $\Delta S_{\mathrm{hw}}$ (nats)")
    legend_below(axb, columns=2, drop=0.27)
    axb.set_title(r"(b) IBM Hardware Entropy Shift ($n_a=2$)", fontweight="bold", pad=8)

    # Panel (c): Disjoint-shot IBM hardware detection AUC (bit-order corrected: 5/5 seeds AUC=1.000!)
    axc = axes[2]
    x_w = np.array([0, 1])
    z_means, z_sems, c_means, c_sems = [], [], [], []
    for ws in (200, 800):
        gw = df6[df6["window_shots"] == ws]
        z_means.append(gw["auc_task_only_Z"].mean()); z_sems.append(gw["auc_task_only_Z"].sem())
        c_means.append(gw["auc_completed_1pauli"].mean()); c_sems.append(gw["auc_completed_1pauli"].sem())
    axc.bar(x_w - 0.17, z_means, width=0.32, yerr=z_sems, capsize=3.5, color=C_RND, label="Task-only $ZZ$ score")
    axc.bar(x_w + 0.17, c_means, width=0.32, yerr=c_sems, capsize=3.5, color=C_MOD, label="Selected 1-Pauli score")
    for idx_x, cm_v in enumerate(c_means):
        axc.text(idx_x + 0.17, cm_v + 0.012, f"{cm_v:.3f}", ha="center", fontsize=7.6, color=C_MOD, fontweight="bold")
    axc.set_xticks(x_w)
    axc.set_xticklabels(["200 shots / window\n(32 disjoint windows)", "800 shots / window\n(8 disjoint windows)"])
    axc.set_ylabel("Hardware clean vs. perturbed AUC")
    axc.set_ylim(0, 1.08)
    axc.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    axc.axhline(0.5, color="#777777", ls=":", lw=0.85)
    legend_below(axc, columns=2, drop=0.27)
    axc.set_title("(c) Disjoint-Shot Hardware Detection", fontweight="bold", pad=8)

    save_fig(fig, "fig6_twopatch_and_ibm_hardware", output)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the recorded case-study CSVs")
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for plot in (make_fig2, make_fig3, make_fig4, make_fig5, make_fig6):
        plot(args.data, args.output)


if __name__ == "__main__":
    main()
