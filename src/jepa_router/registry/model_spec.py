"""Canonical ModelSpec definition shared across data, encoders, onboarding, and inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    """Metadata, provider, pricing, and operational profile for a candidate LLM."""

    model_id: str
    model_version: str = "v1"
    family: str = "generic"
    param_billions: float = 8.0
    context_window: int = 8192
    input_cost_per_1m_usd: float = 0.20
    output_cost_per_1m_usd: float = 0.60
    base_latency_ms: float = 120.0
    ms_per_output_token: float = 8.0
    rate_limit_rpm: int = 1000
    available: bool = True
    is_seen_in_pretrain: bool = True
    tags: tuple[str, ...] = ()
    provider: str = "local"
    capabilities: tuple[tuple[str, float], ...] = ()
    extra: tuple[tuple[str, Any], ...] = field(default=(), repr=False)

    def compute_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Compute exact inference cost in USD from token counts and pricing."""
        return (
            (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m_usd
            + (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m_usd
        )

    def estimate_latency_ms(self, output_tokens: int = 128) -> float:
        """Estimate pre-invocation latency in milliseconds from baseline profile."""
        return float(self.base_latency_ms + self.ms_per_output_token * max(0, output_tokens))

    def metadata_vector(self) -> np.ndarray:
        """Return fixed 8D numeric pre-invocation metadata vector."""
        return np.array(
            [
                np.log1p(max(0.0, self.param_billions)),
                np.log1p(max(0.0, float(self.context_window))),
                np.log1p(max(0.0, self.input_cost_per_1m_usd)),
                np.log1p(max(0.0, self.output_cost_per_1m_usd)),
                np.log1p(max(0.0, self.base_latency_ms)),
                np.log1p(max(0.0, self.ms_per_output_token)),
                np.log1p(max(0, self.rate_limit_rpm)),
                1.0 if self.available else 0.0,
            ],
            dtype=np.float32,
        )

    def capability_dict(self) -> dict[str, float]:
        return dict(self.capabilities)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "provider": self.provider,
            "family": self.family,
            "param_billions": self.param_billions,
            "context_window": self.context_window,
            "input_cost_per_1m_usd": self.input_cost_per_1m_usd,
            "output_cost_per_1m_usd": self.output_cost_per_1m_usd,
            "base_latency_ms": self.base_latency_ms,
            "ms_per_output_token": self.ms_per_output_token,
            "rate_limit_rpm": self.rate_limit_rpm,
            "available": self.available,
            "is_seen_in_pretrain": self.is_seen_in_pretrain,
            "tags": list(self.tags),
            "capabilities": dict(self.capabilities),
        }
