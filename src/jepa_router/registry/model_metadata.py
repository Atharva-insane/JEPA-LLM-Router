"""Pre-invocation model metadata feature extraction and standardization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_router.registry.model_spec import ModelSpec


@dataclass(frozen=True)
class ModelMetadataProfile:
    """Structured view of pre-invocation metadata and pricing properties."""

    model_id: str
    provider: str
    family: str
    param_billions: float
    context_window: int
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    expected_latency_ms: float
    tags: tuple[str, ...] = ()

    @classmethod
    def from_spec(cls, spec: ModelSpec, default_output_tokens: int = 128) -> "ModelMetadataProfile":
        return cls(
            model_id=spec.model_id,
            provider=spec.provider,
            family=spec.family,
            param_billions=spec.param_billions,
            context_window=spec.context_window,
            input_cost_per_1m_usd=spec.input_cost_per_1m_usd,
            output_cost_per_1m_usd=spec.output_cost_per_1m_usd,
            expected_latency_ms=spec.estimate_latency_ms(default_output_tokens),
            tags=spec.tags,
        )


def build_metadata_matrix(specs: list[ModelSpec]) -> np.ndarray:
    """Stack numeric metadata vectors for an ordered list of ModelSpec objects."""
    if not specs:
        return np.zeros((0, 8), dtype=np.float32)
    return np.stack([sp.metadata_vector() for sp in specs], axis=0).astype(np.float32)
