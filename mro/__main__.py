"""Command-line interface for the reproducibility project."""
import argparse
import os
from pathlib import Path
import runpy
import sys

WORKFLOWS = {
    "summary": "mro.runners.summary",
    "figures": "mro.visualization.case_studies",
    "heldout": "mro.runners.heldout",
    "finite-displacement": "mro.runners.finite_displacement",
    "mnist-boundary": "mro.runners.mnist_boundary",
    "check": "mro.runners.check",
}

EXPERIMENTS = {
    24: "exp24_mvp133_vqe_R_manifold",
    25: "exp25_manifold_aware_completion",
    32: "exp32_before_after_completion_evasion",
    33: "exp33_adaptive_pilot_recalibration",
    34: "exp34_mnist_consistency_check",
    39: "exp39_ablation_geometry_mismatch",
    40: "exp40_ablation_candidate_pool_restriction",
    41: "exp41_ceiling_predictability_check",
    42: "exp42_realistic_best_k_adaptive",
    44: "exp44_sublinear_shadow_pilot",
    46: "exp46_alternative_diagnostic_linear_entropy",
    50: "exp50_more_diagnostics",
    52: "exp52_normalized_completion_score",
    53: "exp53_grouped_pauli_baseline",
}


def main():
    parser = argparse.ArgumentParser(
        prog="python -m mro",
        description="Reproduce the reported measurements and controls.",
        epilog="Run a workflow with --help for its input and output options.",
    )
    parser.add_argument("workflow", choices=(*WORKFLOWS, "experiment"))
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    if args.workflow == "experiment":
        experiment = argparse.ArgumentParser(prog="python -m mro experiment")
        experiment.add_argument("number", type=int, choices=EXPERIMENTS)
        experiment.add_argument("--inputs", type=Path, help="Measurement archive directory")
        experiment.add_argument("--output", type=Path, help="Result directory")
        selection, remaining = experiment.parse_known_args(remaining)
        if selection.inputs is not None:
            os.environ["MRO_INPUTS"] = str(selection.inputs)
        if selection.output is not None:
            os.environ["MRO_RESULTS"] = str(selection.output)
        module = "mro.experiments." + EXPERIMENTS[selection.number]
    else:
        module = WORKFLOWS[args.workflow]
    sys.argv[1:] = remaining
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
