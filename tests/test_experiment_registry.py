"""Tests for reproducible offline experiment configuration and run registry (#67)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.experiment_registry import (
    REPRODUCIBILITY_DISCLAIMER,
    ExperimentConfig,
    ExperimentRunRegistry,
    compute_config_hash,
    run_synthetic_experiment,
)


def test_rejects_invalid_configs_and_secrets() -> None:
    with pytest.raises(ValueError, match="seed"):
        compute_config_hash(ExperimentConfig(seed=-1))

    with pytest.raises(ValueError, match="feature_schema"):
        compute_config_hash(ExperimentConfig(feature_schema=""))

    with pytest.raises(ValueError, match="n_estimators"):
        compute_config_hash(ExperimentConfig(hyperparameters={"n_estimators": 0}))

    with pytest.raises(ValueError, match="raw dataset"):
        compute_config_hash(ExperimentConfig(dataset_id="/tmp/secret_raw.csv"))

    with pytest.raises(ValueError, match="Forbidden secret-like key"):
        compute_config_hash(
            ExperimentConfig(hyperparameters={"n_estimators": 10, "api_key": "sk_test_123"})
        )


def test_deterministic_config_hashing() -> None:
    c1 = ExperimentConfig(
        seed=42,
        hyperparameters={"n_estimators": 20, "max_depth": 4, "random_state": 42},
    )
    c2 = ExperimentConfig(
        seed=42,
        hyperparameters={"random_state": 42, "max_depth": 4, "n_estimators": 20},
    )
    c3 = ExperimentConfig(
        seed=99,
        hyperparameters={"n_estimators": 20, "max_depth": 4, "random_state": 99},
    )
    assert compute_config_hash(c1) == compute_config_hash(c2)
    assert compute_config_hash(c1) != compute_config_hash(c3)


def test_registry_preserves_prior_runs_and_tracks_interrupted_status(tmp_path: Path) -> None:
    registry = ExperimentRunRegistry(tmp_path)
    cfg = ExperimentConfig(seed=7)

    first = registry.start_run(cfg, run_id="run_fixed_1")
    registry.complete_run(first["run_id"], output_hashes={"metrics_sha256": "abc"})

    with pytest.raises(FileExistsError):
        registry.start_run(cfg, run_id="run_fixed_1")

    second = registry.start_run(cfg, run_id="run_fixed_2")
    interrupted = registry.interrupt_run(second["run_id"], "SIGINT received")
    assert interrupted["status"] == "interrupted"
    assert interrupted["error"] == "SIGINT received"

    all_runs = registry.list_runs()
    assert [r["run_id"] for r in all_runs] == ["run_fixed_1", "run_fixed_2"]
    assert all_runs[0]["status"] == "completed"
    assert all_runs[1]["status"] == "interrupted"
    assert all_runs[0]["reproducibility_note"] == REPRODUCIBILITY_DISCLAIMER
    assert "not scientific validity" in all_runs[0]["reproducibility_note"]


def test_dry_run_and_synthetic_cli_reproducibility(tmp_path: Path) -> None:
    cfg = ExperimentConfig(seed=42)
    dry = run_synthetic_experiment(cfg, tmp_path / "dry", dry_run=True)
    assert dry["status"] == "completed"
    assert dry["dry_run"] is True
    assert "dry_run_manifest_sha256" in dry["output_hashes"]

    repo_root = Path(__file__).resolve().parents[1]
    reg_dir = tmp_path / "cli_runs"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_experiment.py"),
        "--registry-dir",
        str(reg_dir),
        "--seed",
        "42",
        "--n-estimators",
        "10",
        "--max-depth",
        "3",
    ]
    res1 = subprocess.run(cmd, check=True, capture_output=True, text=True)
    res2 = subprocess.run(cmd, check=True, capture_output=True, text=True)
    out1 = json.loads(res1.stdout)
    out2 = json.loads(res2.stdout)

    assert out1["run_id"] != out2["run_id"]
    assert out1["config_hash"] == out2["config_hash"]
    assert out1["output_hashes"] == out2["output_hashes"]
    assert out1["metrics"] == out2["metrics"]
