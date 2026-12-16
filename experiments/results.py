"""Standardized benchmark result schemas and experiment report artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkResult:
    """Standardized per-run evaluation record traceable to config, dataset, and checkpoint."""

    experiment_name: str
    method: str
    dataset: str
    seed: int

    quality: float
    regret: float
    cost: float
    latency: float

    selection_accuracy: float
    calibration_error: float

    checkpoint_hash: str
    config_hash: str

    # Extended scientific, ranking, calibration, and efficiency fields (optional when N/A)
    rmse: float | None = None
    brier: float | None = None
    kendall_tau: float | None = None
    spearman_rho: float | None = None
    pairwise_acc: float | None = None
    q_at_low_budget: float | None = None
    q_at_mid_budget: float | None = None
    p95_latency_ms: float | None = None
    abstention_rate: float | None = None
    quality_per_dollar: float | None = None
    train_time_sec: float | None = None
    inference_latency_ms: float | None = None
    throughput_qps: float | None = None
    peak_memory_mb: float | None = None
    param_count: int | None = None
    checkpoint_bytes: int | None = None
    regime: str = "iid"
    split_strategy: str = "iid"
    label_budget: int | None = None
    dataset_fingerprint: str = ""
    git_revision: str = "unknown"
    confirmatory: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BenchmarkResult:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class ExperimentReport:
    """Aggregated experimental report tying results to hypotheses and statistical tests."""

    experiment_name: str
    hypothesis: str
    config_hash: str
    git_revision: str
    confirmatory: bool
    config: dict[str, Any]
    results: list[BenchmarkResult]
    aggregated: dict[str, Any] = field(default_factory=dict)
    paired_comparisons: dict[str, Any] = field(default_factory=dict)
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    raw_predictions_paths: dict[str, str] = field(default_factory=dict)
    execution_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "hypothesis": self.hypothesis,
            "config_hash": self.config_hash,
            "git_revision": self.git_revision,
            "confirmatory": self.confirmatory,
            "config": self.config,
            "results": [r.to_dict() for r in self.results],
            "aggregated": self.aggregated,
            "paired_comparisons": self.paired_comparisons,
            "validation_metrics": self.validation_metrics,
            "raw_predictions_paths": self.raw_predictions_paths,
            "execution_metadata": self.execution_metadata,
        }

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentReport:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            experiment_name=raw["experiment_name"],
            hypothesis=raw["hypothesis"],
            config_hash=raw["config_hash"],
            git_revision=raw["git_revision"],
            confirmatory=bool(raw.get("confirmatory", False)),
            config=raw.get("config", {}),
            results=[BenchmarkResult.from_dict(r) for r in raw.get("results", [])],
            aggregated=raw.get("aggregated", {}),
            paired_comparisons=raw.get("paired_comparisons", {}),
            validation_metrics=raw.get("validation_metrics", {}),
            raw_predictions_paths=raw.get("raw_predictions_paths", {}),
            execution_metadata=raw.get("execution_metadata", {}),
        )
