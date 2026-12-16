"""FastAPI HTTP inference service wrapping InferenceRouter and ResponseLogger."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from jepa_router.decision.constraints import RoutingConstraints
from jepa_router.inference.request_context import RequestContext
from jepa_router.inference.router import InferenceRouter


class RouteRequest(BaseModel):
    query_text: str = Field(..., min_length=1)
    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    min_quality_lcb: float | None = None
    ood_abstain_threshold: float | None = None
    allowed_model_ids: list[str] | None = None
    execute_llm: bool = True
    task_hint: str = "unknown"


class ModelScoreSchema(BaseModel):
    model_id: str
    predicted_quality: float
    quality_uncertainty: float
    predicted_cost: float
    predicted_latency: float
    ood_score: float
    quality_lcb: float | None = None
    failure_prob: float | None = None


class RouteResponse(BaseModel):
    request_id: str
    selected_model_id: str | None
    abstained: bool
    escalated: bool
    router_latency_ms: float
    response_text: str | None = None
    actual_cost_usd: float = 0.0
    actual_latency_ms: float = 0.0
    fallback_used: bool = False
    predictions: list[ModelScoreSchema]


class FeedbackRequest(BaseModel):
    request_id: str
    quality: float = Field(..., ge=0.0, le=1.0)
    provenance: str = "online_feedback"


def create_app(router: InferenceRouter) -> FastAPI:
    """Create a FastAPI app exposing routing, model registry, and feedback endpoints."""
    app = FastAPI(title="JEPA-LLM-Router Inference API", version="0.2.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "num_models": len(router.model_ids)}

    @app.get("/models")
    def list_models() -> list[dict[str, Any]]:
        return [router.registry.get(mid).to_dict() for mid in router.model_ids]

    @app.post("/route", response_model=RouteResponse)
    def route_query(req: RouteRequest) -> RouteResponse:
        constraints = RoutingConstraints(
            max_cost_usd=req.max_cost_usd,
            max_latency_ms=req.max_latency_ms,
            min_quality_lcb=req.min_quality_lcb,
            ood_abstain_threshold=req.ood_abstain_threshold,
            allowed_model_ids=tuple(req.allowed_model_ids) if req.allowed_model_ids else None,
        )
        ctx = RequestContext(
            query_text=req.query_text,
            constraints=constraints,
            task_hint=req.task_hint,
        )
        res = router.route(ctx, execute_llm=req.execute_llm)
        return RouteResponse(
            request_id=res.request_id,
            selected_model_id=res.selected_model_id,
            abstained=res.abstained,
            escalated=res.escalated,
            router_latency_ms=res.router_latency_ms,
            response_text=res.response_text,
            actual_cost_usd=res.actual_cost_usd,
            actual_latency_ms=res.actual_latency_ms,
            fallback_used=res.fallback_used,
            predictions=[
                ModelScoreSchema(
                    model_id=p.model_id,
                    predicted_quality=p.predicted_quality,
                    quality_uncertainty=p.quality_uncertainty,
                    predicted_cost=p.predicted_cost,
                    predicted_latency=p.predicted_latency,
                    ood_score=p.ood_score,
                    quality_lcb=p.quality_lcb,
                    failure_prob=p.failure_prob,
                )
                for p in res.predictions
            ],
        )

    @app.post("/feedback")
    def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
        try:
            entry = router.logger.record_quality_feedback(
                req.request_id, req.quality, provenance=req.provenance
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"request_id": entry.request_id, "quality": entry.quality, "provenance": entry.quality_provenance}

    return app
