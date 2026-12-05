"""Input and output locations for the archived experiments."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_ROOT = Path(os.environ.get("MRO_LEGACY_INPUTS", HERE / "data")).expanduser()
RESULTS_DIR = Path(os.environ.get("MRO_LEGACY_RESULTS", HERE / "results")).expanduser()
ARTIFACTS_DIR = INPUT_ROOT / "manifold_artifacts"
