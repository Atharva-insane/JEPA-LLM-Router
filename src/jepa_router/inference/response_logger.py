"""Response logging and unified experience feedback store for future training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from jepa_router.data.schemas import RoutingDataset, RoutingRecord
from jepa_router.inference.request_context import ExecutionResult, RequestContext
from jepa_router.registry.model_registry import ModelRegistry


@dataclass
class ExperienceEntry:
    """Single logged routing interaction with optional delayed quality feedback."""

    request_id: str
    query_text: str
    model_id: str
    model_version: str
    response_text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    timestamp: float
    task_category: str = "unknown"
    quality: float | None = None
    quality_provenance: str = "none"
    abstained: bool = False
    escalated: bool = False
    fallback_used: bool = False


class ResponseLogger:
    """Persists online routing experiences and delayed feedback to JSONL for offline retraining."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, ExperienceEntry] = {}

    def log_execution(self, ctx: RequestContext, result: ExecutionResult) -> ExperienceEntry | None:
        """Record an executed routing interaction (skips abstentions without model invocation)."""
        if result.abstained or result.selected_model_id is None or result.error is not None:
            return None
        entry = ExperienceEntry(
            request_id=result.request_id,
            query_text=ctx.query_text,
            model_id=result.selected_model_id,
            model_version=result.model_version or "v1",
            response_text=result.response_text or "",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.actual_cost_usd,
            latency_ms=result.actual_latency_ms,
            timestamp=ctx.timestamp,
            task_category=ctx.task_hint,
            quality=result.quality_score,
            quality_provenance=result.quality_provenance,
            abstained=result.abstained,
            escalated=result.escalated,
            fallback_used=result.fallback_used,
        )
        self._entries[entry.request_id] = entry
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(entry)) + "\n")
        return entry

    def record_quality_feedback(
        self,
        request_id: str,
        quality: float,
        *,
        provenance: str = "online_feedback",
    ) -> ExperienceEntry:
        """Attach delayed human/judge quality evaluation to an existing logged experience."""
        if not (0.0 <= quality <= 1.0):
            raise ValueError(f"quality must be in [0, 1], got {quality}")
        if request_id not in self._entries:
            raise KeyError(f"Unknown request_id {request_id!r}")
        entry = self._entries[request_id]
        entry.quality = float(quality)
        entry.quality_provenance = provenance
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "quality_feedback",
                            "request_id": request_id,
                            "quality": entry.quality,
                            "quality_provenance": provenance,
                        }
                    )
                    + "\n"
                )
        return entry

    @property
    def entries(self) -> list[ExperienceEntry]:
        return list(self._entries.values())

    def to_routing_dataset(
        self,
        registry: ModelRegistry,
        *,
        split_name: str = "pretrain",
    ) -> RoutingDataset:
        """Convert logged experiences into a RoutingDataset for future JEPA/downstream training."""
        records = [
            RoutingRecord(
                query_id=e.request_id,
                query_text=e.query_text,
                response_text=e.response_text,
                model_id=e.model_id,
                model_version=e.model_version,
                quality=e.quality,
                quality_provenance=e.quality_provenance,
                latency_ms=e.latency_ms,
                input_tokens=e.input_tokens,
                output_tokens=e.output_tokens,
                cost_usd=e.cost_usd,
                timestamp=e.timestamp,
                task_category=e.task_category,
                split_group=e.request_id,
            )
            for e in self._entries.values()
        ]
        return RoutingDataset(records, registry=registry, split_name=split_name)
