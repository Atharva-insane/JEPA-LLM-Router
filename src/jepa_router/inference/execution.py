"""Execution helper bridging DecisionEngine choices with ModelClient invocation."""

from __future__ import annotations

from jepa_router.decision.selection import RoutingDecision
from jepa_router.decision.utility import ModelPrediction
from jepa_router.inference.model_client import ModelClient
from jepa_router.inference.request_context import ExecutionResult, RequestContext


class InferenceExecutor:
    """Executes routing decisions via ModelClient with fallback ordering by utility."""

    def __init__(self, client: ModelClient) -> None:
        self.client = client

    def execute(
        self,
        ctx: RequestContext,
        predictions: list[ModelPrediction],
        decision: RoutingDecision,
        *,
        router_latency_ms: float,
        execute_llm: bool = True,
    ) -> ExecutionResult:
        abstained = bool(decision.abstained[0])
        escalated = bool(decision.escalated[0])
        chosen_idx = int(decision.chosen_model_idx[0])

        if abstained or chosen_idx < 0:
            return ExecutionResult(
                request_id=ctx.request_id,
                selected_model_id=None,
                abstained=True,
                escalated=escalated,
                router_latency_ms=router_latency_ms,
                predictions=predictions,
            )

        selected_id = predictions[chosen_idx].model_id
        if not execute_llm:
            return ExecutionResult(
                request_id=ctx.request_id,
                selected_model_id=selected_id,
                abstained=False,
                escalated=escalated,
                router_latency_ms=router_latency_ms,
                predictions=predictions,
                actual_cost_usd=float(decision.expected_cost_usd[0]),
                actual_latency_ms=float(decision.expected_latency_ms[0]),
            )

        # Order remaining feasible models by utility as fallbacks
        util_row = decision.utility_scores[0]
        ranked_indices = [
            int(i) for i in (-util_row).argsort() if i != chosen_idx and util_row[i] > float("-inf")
        ]
        fallbacks = [predictions[i].model_id for i in ranked_indices]

        try:
            call_res = self.client.invoke(selected_id, ctx.query_text, fallback_model_ids=fallbacks)
            return ExecutionResult(
                request_id=ctx.request_id,
                selected_model_id=call_res.model_id,
                abstained=False,
                escalated=escalated,
                router_latency_ms=router_latency_ms,
                predictions=predictions,
                response_text=call_res.response.text,
                model_version=call_res.response.model_version,
                input_tokens=call_res.response.input_tokens,
                output_tokens=call_res.response.output_tokens,
                actual_cost_usd=call_res.cost_usd,
                actual_latency_ms=call_res.response.latency_ms,
                fallback_used=call_res.fallback_used,
            )
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(
                request_id=ctx.request_id,
                selected_model_id=selected_id,
                abstained=False,
                escalated=escalated,
                router_latency_ms=router_latency_ms,
                predictions=predictions,
                error=str(exc),
            )
