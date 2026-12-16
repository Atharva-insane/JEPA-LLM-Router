"""Centralized ModelRegistry serving as single source of truth across the system."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np

from jepa_router.registry.model_capabilities import CapabilityProfile
from jepa_router.registry.model_metadata import ModelMetadataProfile, build_metadata_matrix
from jepa_router.registry.model_spec import ModelSpec
from jepa_router.registry.model_versions import VersionTracker


class ModelRegistry:
    """Ordered registry of candidate LLMs, pricing, versions, capabilities, and representations."""

    def __init__(self, specs: Iterable[ModelSpec] = ()) -> None:
        self._specs: dict[str, ModelSpec] = {}
        self._capabilities: dict[str, CapabilityProfile] = {}
        self._representations: dict[str, np.ndarray] = {}
        self._rate_limits_remaining: dict[str, int] = {}
        self.versions = VersionTracker()
        for spec in specs:
            self.register(spec)

    def register(self, spec: ModelSpec, *, representation: np.ndarray | None = None) -> None:
        self._specs[spec.model_id] = spec
        self._capabilities[spec.model_id] = CapabilityProfile.from_spec(spec)
        self._rate_limits_remaining.setdefault(spec.model_id, spec.rate_limit_rpm)
        self.versions.record(spec.model_id, spec.model_version, active=spec.available)
        if representation is not None:
            self._representations[spec.model_id] = np.asarray(representation, dtype=np.float32)

    def update_availability(self, model_id: str, available: bool) -> None:
        spec = self.get(model_id)
        self._specs[model_id] = replace(spec, available=available)

    def set_representation(self, model_id: str, embedding: np.ndarray) -> None:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id {model_id!r}")
        self._representations[model_id] = np.asarray(embedding, dtype=np.float32)

    def get_representation(self, model_id: str) -> np.ndarray | None:
        return self._representations.get(model_id)

    def set_rate_limit_remaining(self, model_id: str, remaining: int) -> None:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id {model_id!r}")
        self._rate_limits_remaining[model_id] = max(0, int(remaining))

    def consume_rate_limit(self, model_id: str, count: int = 1) -> None:
        if model_id in self._rate_limits_remaining:
            self._rate_limits_remaining[model_id] = max(0, self._rate_limits_remaining[model_id] - count)

    def rate_limits_array(self, model_ids: Iterable[str] | None = None) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return np.array([self._rate_limits_remaining.get(m, self.get(m).rate_limit_rpm) for m in ids], dtype=np.int64)

    def availability_array(self, model_ids: Iterable[str] | None = None) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return np.array([self.get(m).available for m in ids], dtype=bool)

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id {model_id!r}")
        return self._specs[model_id]

    def metadata_profile(self, model_id: str) -> ModelMetadataProfile:
        return ModelMetadataProfile.from_spec(self.get(model_id))

    def capability_profile(self, model_id: str) -> CapabilityProfile:
        if model_id not in self._capabilities:
            raise KeyError(f"Unknown model_id {model_id!r}")
        return self._capabilities[model_id]

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    @property
    def model_ids(self) -> list[str]:
        return list(self._specs.keys())

    @property
    def seen_model_ids(self) -> list[str]:
        return [mid for mid, sp in self._specs.items() if sp.is_seen_in_pretrain]

    @property
    def unseen_model_ids(self) -> list[str]:
        return [mid for mid, sp in self._specs.items() if not sp.is_seen_in_pretrain]

    def index_of(self, model_id: str) -> int:
        return self.model_ids.index(model_id)

    def metadata_matrix(self, model_ids: Iterable[str] | None = None) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return build_metadata_matrix([self.get(mid) for mid in ids])

    def estimate_costs_usd(
        self,
        input_tokens: int,
        output_tokens: int = 128,
        model_ids: Iterable[str] | None = None,
    ) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return np.array(
            [self.get(mid).compute_cost_usd(input_tokens, output_tokens) for mid in ids],
            dtype=np.float32,
        )

    def estimate_latencies_ms(
        self,
        output_tokens: int = 128,
        model_ids: Iterable[str] | None = None,
    ) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return np.array(
            [self.get(mid).estimate_latency_ms(output_tokens) for mid in ids],
            dtype=np.float32,
        )
