"""Check the observability geometry using synthetic density matrices."""
import argparse
from pathlib import Path

from mro.measurement.observability import self_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Measurement archive for the optional BloodMNIST fixture")
    args = parser.parse_args()
    artifact = None
    if args.inputs is not None:
        artifact = args.inputs / "manifold_artifacts/bloodmnist_seed44_before.npz"
        if not artifact.is_file():
            parser.error(f"Required fixture was not found: {artifact}")
    self_test(artifact)


if __name__ == "__main__":
    main()
