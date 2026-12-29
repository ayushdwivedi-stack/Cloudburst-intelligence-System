"""CLI entry point for reproducible offline CloudBurst experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.experiment_registry import ExperimentConfig, run_synthetic_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a reproducible offline experiment and record it in the local run registry."
    )
    parser.add_argument("--registry-dir", default=".cloudburst_runs", help="Directory for local run records")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--n-estimators", type=int, default=20, help="RandomForest n_estimators")
    parser.add_argument("--max-depth", type=int, default=4, help="RandomForest max_depth")
    parser.add_argument("--dataset-id", default="synthetic_tabular_v1", help="Logical dataset identifier")
    parser.add_argument("--dry-run", action="store_true", help="Validate and record config without training")
    args = parser.parse_args(argv)

    config = ExperimentConfig(
        seed=args.seed,
        dataset_id=args.dataset_id,
        hyperparameters={
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "random_state": args.seed,
        },
    )
    record = run_synthetic_experiment(config, args.registry_dir, dry_run=args.dry_run)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
