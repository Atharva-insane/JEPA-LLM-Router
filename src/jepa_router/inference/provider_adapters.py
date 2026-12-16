"""Provider adapter abstractions for offline simulation and optional live LLM APIs."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np

from jepa_router.registry.model_spec import ModelSpec


def approx_tokens(text: str) -> int:
    return max(1, int(np.ceil(len(text) / 4.0)))


@dataclass
class ProviderResponse:
    """Raw output returned by an LLM provider adapter."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model_version: str


class BaseProviderAdapter(ABC):
    """Abstract provider interface keeping external LLM APIs optional."""

    @abstractmethod
    def generate(self, spec: ModelSpec, query_text: str, *, timeout_sec: float = 30.0) -> ProviderResponse:
        """Invoke the target LLM (or offline simulator) and return text + metering."""


class SimulatedProviderAdapter(BaseProviderAdapter):
    """Deterministic offline provider simulator using ModelSpec latency and token profiles."""

    def __init__(self, *, default_output_tokens: int = 96, seed: int = 0) -> None:
        self.default_output_tokens = default_output_tokens
        self.rng = np.random.default_rng(seed)

    def generate(self, spec: ModelSpec, query_text: str, *, timeout_sec: float = 30.0) -> ProviderResponse:
        del timeout_sec
        if not spec.available:
            raise RuntimeError(f"Model {spec.model_id!r} is marked unavailable.")
        in_tok = approx_tokens(query_text)
        out_tok = max(16, int(self.default_output_tokens + self.rng.integers(-12, 16)))
        lat_ms = float(max(10.0, spec.estimate_latency_ms(out_tok)))
        text = f"[{spec.model_id}@{spec.model_version} simulated response ({out_tok} tok)] {query_text[:80]}"
        return ProviderResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=lat_ms,
            model_version=spec.model_version,
        )


class CallableProviderAdapter(BaseProviderAdapter):
    """Wraps a user-supplied callable `(model_id, query_text) -> str | ProviderResponse`."""

    def __init__(self, fn: Callable[[str, str], str | ProviderResponse]) -> None:
        self.fn = fn

    def generate(self, spec: ModelSpec, query_text: str, *, timeout_sec: float = 30.0) -> ProviderResponse:
        del timeout_sec
        t0 = time.perf_counter()
        res = self.fn(spec.model_id, query_text)
        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
        if isinstance(res, ProviderResponse):
            return res
        text = str(res)
        return ProviderResponse(
            text=text,
            input_tokens=approx_tokens(query_text),
            output_tokens=approx_tokens(text),
            latency_ms=elapsed_ms,
            model_version=spec.model_version,
        )
