"""Pre-invocation RequestContext and post-decision ExecutionResult schemas."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from jepa_router.decision.utility import ModelPrediction
from jepa_router.decision.constraints import RoutingConstraints


@dataclass
class RequestContext:
    """Strictly pre-invocation query context passed into the inference router."""

    query_text: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    query_embedding: np.ndarray | None = None
    query_meta: np.ndarray | None = None
    constraints: RoutingConstraints = field(default_factory=RoutingConstraints)
    timestamp: float = field(default_factory=lambda: datetime.now(timezone.utc).timestamp())
    task_hint: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    """Complete routing and optional LLM execution outcome."""

    request_id: str
    selected_model_id: str | None
    abstained: bool
    escalated: bool
    router_latency_ms: float
    predictions: list[ModelPrediction]
    response_text: str | None = None
    model_version: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    actual_cost_usd: float = 0.0
    actual_latency_ms: float = 0.0
    fallback_used: bool = False
    error: str | None = None
    quality_score: float | None = None
    quality_provenance: str = "none"
