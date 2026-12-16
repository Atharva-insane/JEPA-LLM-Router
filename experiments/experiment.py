"""Experiment configuration schema with YAML/JSON serialization and hashing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from jepa_router.utils import compute_config_fingerprint


@dataclass
class ExperimentConfig:
    """Declarative specification for a reproducible JEPA-LLM-Router experiment."""

    experiment_name: str
    hypothesis: str = "Exploratory evaluation of JEPA-LLM-Router."
    dataset_world: str = "balanced_general"
    n_queries: int = 360
    eval_n_queries: int | None = None
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    split_strategy: str = "group"
    pretrain_regime: str = "iid"
    eval_regime: str = "iid"
    methods: list[str] = field(
        default_factory=lambda: [
            "jepa",
            "frozen_ridge",
            "supervised_transformer",
            "supervised_same_arch",
            "latent_regression",
            "cheapest",
            "strongest",
            "random",
        ]
    )
    jepa_config: dict[str, Any] = field(default_factory=dict)
    pretrain_epochs: int = 10
    stage2_steps: int = 200
    batch_size: int = 64
    label_budget: int | None = None
    cost_budget_points_usd: list[float] = field(default_factory=lambda: [0.0005, 0.0015])
    reference_method: str = "jepa"
    correction_method: str = "holm"
    confirmatory: bool = False
    output_dir: str = "experiments/runs"
    save_raw_predictions: bool = True
    save_checkpoints: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        return compute_config_fingerprint(self.to_dict())

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in YAML config {path}")
        return cls.from_dict(raw)

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target
