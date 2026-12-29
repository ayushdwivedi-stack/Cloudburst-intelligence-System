"""Reproducible offline experiment configuration and immutable local run registry.

Records deterministic execution metadata for local reproducibility only;
does not establish scientific validity or operational calibration.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.prediction.feature_contract import TABULAR_V1

REPRODUCIBILITY_DISCLAIMER = (
    "Reproducibility record only: identical config_hash and output_hashes confirm "
    "deterministic local execution, not scientific validity or operational warning accuracy."
)

_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "token",
        "password",
        "passwd",
        "auth_token",
        "twilio_auth_token",
        "anthropic_api_key",
        "credentials",
        "private_key",
    }
)


def _contains_secret_key(obj: Any) -> str | None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_lower = str(k).strip().lower()
            if key_lower in _FORBIDDEN_SECRET_KEYS or any(
                tok in key_lower for tok in ("secret", "password", "token", "api_key")
            ):
                return str(k)
            nested = _contains_secret_key(v)
            if nested is not None:
                return nested
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nested = _contains_secret_key(item)
            if nested is not None:
                return nested
    return None


def _looks_like_raw_dataset_path(value: str) -> bool:
    lower = value.strip().lower()
    return lower.endswith((".csv", ".parquet", ".feather", ".xlsx")) or os.path.isabs(value)


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated, versioned offline experiment configuration."""

    schema_version: str = "1.0"
    seed: int = 42
    feature_schema: str = "TABULAR_V1"
    feature_names: tuple[str, ...] = field(default_factory=lambda: tuple(TABULAR_V1.names))
    model_family: str = "random_forest"
    hyperparameters: dict[str, Any] = field(
        default_factory=lambda: {"n_estimators": 20, "max_depth": 4, "random_state": 42}
    )
    dataset_id: str = "synthetic_tabular_v1"
    notes: str = ""

    def validate(self) -> None:
        if not self.schema_version or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not self.feature_schema or not self.feature_schema.strip():
            raise ValueError("feature_schema must be non-empty")
        if not self.feature_names:
            raise ValueError("feature_names must not be empty")
        if not self.model_family or not self.model_family.strip():
            raise ValueError("model_family must be non-empty")
        if not self.dataset_id or not self.dataset_id.strip():
            raise ValueError("dataset_id must be non-empty")
        if _looks_like_raw_dataset_path(self.dataset_id):
            raise ValueError("dataset_id must be a logical identifier, not a raw dataset file path")
        if not isinstance(self.hyperparameters, Mapping) or not self.hyperparameters:
            raise ValueError("hyperparameters must be a non-empty mapping")

        n_estimators = self.hyperparameters.get("n_estimators")
        if n_estimators is not None and (not isinstance(n_estimators, int) or n_estimators <= 0):
            raise ValueError("hyperparameters.n_estimators must be a positive integer")

        max_depth = self.hyperparameters.get("max_depth")
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth <= 0):
            raise ValueError("hyperparameters.max_depth must be a positive integer or None")

        secret_key = _contains_secret_key(self.to_dict())
        if secret_key is not None:
            raise ValueError(f"Forbidden secret-like key in experiment config: {secret_key}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "feature_schema": self.feature_schema,
            "feature_names": list(self.feature_names),
            "model_family": self.model_family,
            "hyperparameters": dict(self.hyperparameters),
            "dataset_id": self.dataset_id,
            "notes": self.notes,
        }


def compute_config_hash(config: ExperimentConfig) -> str:
    """Return a deterministic SHA-256 hex digest of a validated ExperimentConfig."""
    config.validate()
    canonical = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_bytes_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def collect_environment_metadata() -> dict[str, str]:
    """Capture safe runtime metadata without reading environment secrets."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentRunRegistry:
    """Append-only local JSON registry preserving immutable experiment run records."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.runs_dir = self.registry_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _run_path(self, run_id: str) -> Path:
        safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != run_id:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.runs_dir / f"{safe_id}.json"

    def start_run(
        self,
        config: ExperimentConfig,
        *,
        dry_run: bool = False,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        config_hash = compute_config_hash(config)
        assigned_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        path = self._run_path(assigned_id)
        if path.exists():
            raise FileExistsError(f"Run {assigned_id!r} already exists; prior runs are immutable")

        record: dict[str, Any] = {
            "run_id": assigned_id,
            "status": "running",
            "dry_run": dry_run,
            "config_hash": config_hash,
            "config_snapshot": config.to_dict(),
            "environment": collect_environment_metadata(),
            "output_hashes": {},
            "metrics": {},
            "error": None,
            "reproducibility_note": REPRODUCIBILITY_DISCLAIMER,
            "started_at": _utc_now_iso(),
            "finished_at": None,
        }
        path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        return record

    def _finalize_run(
        self,
        run_id: str,
        *,
        status: str,
        output_hashes: Mapping[str, str] | None = None,
        metrics: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        path = self._run_path(run_id)
        if not path.exists():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "running":
            raise ValueError(f"Run {run_id!r} is already finalized with status={record.get('status')!r}")

        record["status"] = status
        if output_hashes is not None:
            record["output_hashes"] = dict(output_hashes)
        if metrics is not None:
            record["metrics"] = dict(metrics)
        record["error"] = error
        record["finished_at"] = _utc_now_iso()
        path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        return record

    def complete_run(
        self,
        run_id: str,
        *,
        output_hashes: Mapping[str, str] | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._finalize_run(
            run_id,
            status="completed",
            output_hashes=output_hashes or {},
            metrics=metrics or {},
        )

    def interrupt_run(self, run_id: str, reason: str = "Interrupted by user or signal") -> dict[str, Any]:
        return self._finalize_run(run_id, status="interrupted", error=reason)

    def fail_run(self, run_id: str, error: str) -> dict[str, Any]:
        return self._finalize_run(run_id, status="failed", error=error)

    def get_run(self, run_id: str) -> dict[str, Any]:
        path = self._run_path(run_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def list_runs(self) -> list[dict[str, Any]]:
        records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(self.runs_dir.glob("*.json"))
        ]
        return sorted(records, key=lambda r: r.get("started_at", ""))


def build_synthetic_training_fixture(
    seed: int = 42,
    n_samples: int = 64,
    feature_names: Sequence[str] = TABULAR_V1.names,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a tiny deterministic synthetic fixture matching TABULAR_V1 (no raw data)."""
    rng = np.random.default_rng(seed)
    data = {name: rng.normal(loc=10.0, scale=2.0, size=n_samples) for name in feature_names}
    df = pd.DataFrame(data, columns=list(feature_names))
    labels = pd.Series((df.iloc[:, 0] > df.iloc[:, 0].median()).astype(int), name="label")
    return df, labels


def run_synthetic_experiment(
    config: ExperimentConfig,
    registry_dir: str | Path,
    *,
    dry_run: bool = False,
    n_samples: int = 64,
) -> dict[str, Any]:
    """Execute a reproducible dry-run or tiny synthetic RF experiment and record it."""
    registry = ExperimentRunRegistry(registry_dir)
    record = registry.start_run(config, dry_run=dry_run)
    run_id = record["run_id"]

    try:
        if dry_run:
            dry_payload = json.dumps(
                {"config_hash": record["config_hash"], "dry_run": True},
                sort_keys=True,
            ).encode("utf-8")
            return registry.complete_run(
                run_id,
                output_hashes={"dry_run_manifest_sha256": compute_bytes_hash(dry_payload)},
                metrics={"dry_run": True},
            )

        X, y = build_synthetic_training_fixture(
            seed=config.seed,
            n_samples=n_samples,
            feature_names=config.feature_names,
        )
        split = max(1, int(len(X) * 0.75))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        rf_params = dict(config.hyperparameters)
        rf_params.setdefault("random_state", config.seed)
        clf = RandomForestClassifier(**rf_params)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = round(float(accuracy_score(y_test, preds)), 4)

        metrics_payload = {"synthetic_accuracy": acc, "n_train": len(X_train), "n_test": len(X_test)}
        metrics_bytes = json.dumps(metrics_payload, sort_keys=True).encode("utf-8")
        return registry.complete_run(
            run_id,
            output_hashes={"metrics_sha256": compute_bytes_hash(metrics_bytes)},
            metrics=metrics_payload,
        )
    except KeyboardInterrupt:
        return registry.interrupt_run(run_id, "Interrupted during experiment execution")
    except Exception as exc:  # noqa: BLE001
        registry.fail_run(run_id, str(exc))
        raise
