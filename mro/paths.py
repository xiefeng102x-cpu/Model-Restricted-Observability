"""Project paths for experiments that consume recorded states and Jacobians."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = Path(os.environ.get("MRO_INPUTS", PROJECT_ROOT / "data")).expanduser()
RESULTS_DIR = Path(os.environ.get("MRO_RESULTS", PROJECT_ROOT / "results")).expanduser()
ARTIFACTS_DIR = INPUT_ROOT / "manifold_artifacts"
