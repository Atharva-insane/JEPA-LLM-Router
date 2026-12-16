"""Validated configuration dataclasses for reproducible JEPA-LLM-Router experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class DataConfig:
    """Configuration for synthetic world generation or real dataset ingestion."""

    source: Literal["synthetic", "jsonl", "parquet"] = "synthetic"
    world_id: str = "world_default"
    n_queries: int = 4000
    n_pretrain_unlabeled: int = 2500
    n_train_sup: int = 600
    n_val: int = 300
    n_cal: int = 300
    n_test: int = 800
    split_strategy: Literal["group", "temporal", "hybrid"] = "group"
    inject_quality_leakage: bool = False
    seed: int = 0
    dataset_path: str | None = None

    def validate(self) -> None:
        if self.n_queries <= 0:
            raise ValueError("n_queries must be positive.")
        if self.n_train_sup <= 0 or self.n_val <= 0 or self.n_cal <= 0 or self.n_test <= 0:
            raise ValueError("All evaluation and training splits must be non-empty.")
        if self.source != "synthetic" and not self.dataset_path:
            raise ValueError("dataset_path is required for non-synthetic sources.")


@dataclass
class EncoderConfig:
    """Configuration for pretrained semantic encoder and context/target projections."""

    text_model_name: str = "BAAI/bge-base-en-v1.5"
    text_dim: int = 768
    freeze_text_backbone: bool = True
    latent_dim: int = 128
    hidden_dim: int = 256
    model_repr_type: Literal["id", "metadata", "behavioural", "hybrid"] = "hybrid"
    model_emb_dim: int = 32
    ema_tau_start: float = 0.99
    ema_tau_end: float = 0.999
    ema_schedule: Literal["constant", "cosine"] = "cosine"

    def validate(self) -> None:
        if self.text_dim <= 0 or self.latent_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("Encoder dimensions must be positive.")
        if not (0.0 <= self.ema_tau_start <= self.ema_tau_end < 1.0):
            raise ValueError("EMA momentum must satisfy 0 <= tau_start <= tau_end < 1.")


@dataclass
class JEPAConfig:
    """Configuration for conditional predictor and probabilistic head variants."""

    predictor_type: Literal["concat_mlp", "film", "transformer"] = "film"
    probabilistic_mode: Literal["deterministic", "gaussian", "mixture", "ensemble"] = "deterministic"
    num_mixture_components: int = 4
    ensemble_size: int = 5
    dropout: float = 0.1
    transformer_heads: int = 4
    transformer_layers: int = 2
    disable_model_conditioning: bool = False

    def validate(self) -> None:
        if self.num_mixture_components < 1:
            raise ValueError("num_mixture_components must be >= 1.")
        if self.ensemble_size < 1:
            raise ValueError("ensemble_size must be >= 1.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1).")


@dataclass
class LossConfig:
    """Modular loss weights and regularization hyperparameters."""

    prediction_loss: Literal["mse", "cosine", "nll"] = "mse"
    regularizer: Literal["none", "vicreg", "sigreg", "both"] = "vicreg"
    reg_weight: float = 0.1
    vicreg_var_weight: float = 1.0
    vicreg_cov_weight: float = 0.04
    sigreg_num_slices: int = 64
    quality_loss_type: Literal["bce", "mse", "huber"] = "bce"
    ranking_loss_weight: float = 0.25
    ranking_margin: float = 0.05

    def validate(self) -> None:
        if self.reg_weight < 0 or self.ranking_loss_weight < 0:
            raise ValueError("Loss weights must be non-negative.")
        if self.sigreg_num_slices <= 0:
            raise ValueError("sigreg_num_slices must be positive.")


@dataclass
class UncertaintyConfig:
    """Configuration for aleatoric, epistemic, OOD, and conformal calibration."""

    ood_method: Literal["mahalanobis", "knn_cosine", "hybrid"] = "mahalanobis"
    ood_shrinkage: float = 1e-2
    conformal_alpha: float = 0.10
    failure_threshold: float = 0.15
    calibrate_on_split: Literal["cal"] = "cal"

    def validate(self) -> None:
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError("conformal_alpha must lie in (0, 1).")
        if self.ood_shrinkage < 0.0:
            raise ValueError("ood_shrinkage must be non-negative.")


@dataclass
class OnboardingConfig:
    """Configuration for unseen LLM onboarding experiments."""

    mode: Literal["zero_shot", "unsupervised", "few_shot"] = "few_shot"
    adapter_type: Literal["embedding", "embedding_proj", "film", "lora", "supervised"] = "embedding"
    k_samples: int = 20
    lora_rank: int = 4
    adapt_steps: int = 300
    adapt_lr: float = 1e-2

    def validate(self) -> None:
        if self.k_samples < 0 or self.adapt_steps <= 0 or self.adapt_lr <= 0:
            raise ValueError("Invalid onboarding hyperparameters.")


@dataclass
class RoutingConfig:
    """Cost-, quality-, latency-, and risk-aware routing policy parameters."""

    cost_weight: float = 0.3
    risk_weight: float = 0.5
    latency_weight: float = 0.0
    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    min_quality_lcb: float | None = None
    ood_abstain_threshold: float | None = None
    epistemic_abstain_threshold: float | None = None
    enable_cascade: bool = False
    cascade_confidence_threshold: float = 0.85


@dataclass
class EvalConfig:
    """Evaluation and statistical benchmarking settings."""

    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    regret_cost_weights: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.6])

    def validate(self) -> None:
        if not self.seeds:
            raise ValueError("At least one seed is required.")
        if self.n_bootstrap < 100:
            raise ValueError("n_bootstrap should be >= 100.")


@dataclass
class ProjectConfig:
    """Top-level validated experiment configuration."""

    experiment_name: str = "jepa_router_default"
    output_dir: str = "artifacts/runs"
    device: str = "cpu"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    jepa: JEPAConfig = field(default_factory=JEPAConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    onboarding: OnboardingConfig = field(default_factory=OnboardingConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        self.data.validate()
        self.encoder.validate()
        self.jepa.validate()
        self.loss.validate()
        self.uncertainty.validate()
        self.onboarding.validate()
        self.evaluation.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        cfg = cls(
            experiment_name=raw.get("experiment_name", "jepa_router_default"),
            output_dir=raw.get("output_dir", "artifacts/runs"),
            device=raw.get("device", "cpu"),
            seed=raw.get("seed", 42),
            data=DataConfig(**raw.get("data", {})),
            encoder=EncoderConfig(**raw.get("encoder", {})),
            jepa=JEPAConfig(**raw.get("jepa", {})),
            loss=LossConfig(**raw.get("loss", {})),
            uncertainty=UncertaintyConfig(**raw.get("uncertainty", {})),
            onboarding=OnboardingConfig(**raw.get("onboarding", {})),
            routing=RoutingConfig(**raw.get("routing", {})),
            evaluation=EvalConfig(**raw.get("evaluation", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
