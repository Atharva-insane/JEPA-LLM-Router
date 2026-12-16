"""ModelClient handling retries, timeouts, rate limits, and fallback execution."""

from __future__ import annotations

import time
from dataclasses import dataclass

from jepa_router.inference.provider_adapters import BaseProviderAdapter, ProviderResponse, SimulatedProviderAdapter
from jepa_router.registry.model_registry import ModelRegistry


@dataclass
class ClientCallResult:
    """Result from invoking ModelClient including retry/fallback metadata."""

    model_id: str
    response: ProviderResponse
    cost_usd: float
    fallback_used: bool
    attempts: int


class ModelClient:
    """Executes LLM calls across registered providers with retry and fallback chains."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        adapters: dict[str, BaseProviderAdapter] | None = None,
        default_adapter: BaseProviderAdapter | None = None,
        max_retries: int = 2,
        backoff_sec: float = 0.05,
        timeout_sec: float = 30.0,
    ) -> None:
        self.registry = registry
        self.adapters = adapters or {}
        self.default_adapter = default_adapter or SimulatedProviderAdapter()
        self.max_retries = max(1, max_retries)
        self.backoff_sec = backoff_sec
        self.timeout_sec = timeout_sec

    def _adapter_for(self, provider: str) -> BaseProviderAdapter:
        return self.adapters.get(provider, self.default_adapter)

    def invoke(
        self,
        primary_model_id: str,
        query_text: str,
        *,
        fallback_model_ids: list[str] | None = None,
    ) -> ClientCallResult:
        """Invoke primary model with retries, falling back along ordered alternatives if needed."""
        candidates = [primary_model_id] + [
            m for m in (fallback_model_ids or []) if m != primary_model_id
        ]
        last_err: Exception | None = None
        total_attempts = 0

        for idx, mid in enumerate(candidates):
            spec = self.registry.get(mid)
            if not spec.available:
                last_err = RuntimeError(f"Model {mid!r} unavailable.")
                continue
            adapter = self._adapter_for(spec.provider)
            for attempt in range(self.max_retries):
                total_attempts += 1
                try:
                    resp = adapter.generate(spec, query_text, timeout_sec=self.timeout_sec)
                    self.registry.consume_rate_limit(mid, 1)
                    cost = spec.compute_cost_usd(resp.input_tokens, resp.output_tokens)
                    return ClientCallResult(
                        model_id=mid,
                        response=resp,
                        cost_usd=cost,
                        fallback_used=(idx > 0),
                        attempts=total_attempts,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if attempt + 1 < self.max_retries and self.backoff_sec > 0:
                        time.sleep(self.backoff_sec * (2 ** attempt))

        raise RuntimeError(f"All candidate models failed ({candidates}): {last_err}")
