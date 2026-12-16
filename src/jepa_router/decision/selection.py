"""Decision engine selecting optimal LLMs from standardized ModelPrediction batches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_router.config import RoutingConfig
from jepa_router.decision.constraints import RoutingConstraints
from jepa_router.decision.policies import CascadeRoutingPolicy, ConstrainedUtilityPolicy, RoutingPolicy
from jepa_router.decision.utility import (
    LinearRiskUtility,
    ModelPrediction,
    UtilityFunction,
    predictions_to_arrays,
)
from jepa_router.uncertainty.estimators import UncertaintyBundle


@dataclass
class RoutingDecision:
    """Batch routing output including selected model indices, abstentions, and escalations."""

    chosen_model_idx: np.ndarray     # (N,) int, -1 indicates abstention
    abstained: np.ndarray            # (N,) bool
    escalated: np.ndarray            # (N,) bool
    expected_quality: np.ndarray     # (N,) float
    expected_cost_usd: np.ndarray    # (N,) float
    expected_latency_ms: np.ndarray  # (N,) float
    utility_scores: np.ndarray       # (N, M) float (-inf for infeasible)
    chosen_model_ids: list[str | None] | None = None


class DecisionEngine:
    """Stateless policy-driven decision engine decoupled from predictor implementation."""

    def __init__(
        self,
        config: RoutingConfig | None = None,
        *,
        utility_fn: UtilityFunction | None = None,
        policy: RoutingPolicy | None = None,
        constraints: RoutingConstraints | None = None,
    ) -> None:
        self.config = config or RoutingConfig()
        self.constraints = constraints or RoutingConstraints.from_routing_config(self.config)
        self.utility_fn = utility_fn or LinearRiskUtility(
            cost_weight=self.config.cost_weight,
            risk_weight=self.config.risk_weight,
            latency_weight=self.config.latency_weight,
        )
        if policy is not None:
            self.policy = policy
        elif self.config.enable_cascade:
            self.policy = CascadeRoutingPolicy(
                confidence_threshold=self.config.cascade_confidence_threshold,
                risk_weight=self.config.risk_weight,
            )
        else:
            self.policy = ConstrainedUtilityPolicy()

    def decide_from_predictions(
        self,
        predictions: list[list[ModelPrediction]],
        *,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
    ) -> RoutingDecision:
        """Select optimal models directly from standardized ModelPrediction lists."""
        packed = predictions_to_arrays(predictions)
        model_ids: list[str] = packed["model_ids"]  # type: ignore[assignment]
        q_hat: np.ndarray = packed["quality_hat"]  # type: ignore[assignment]
        unc_std: np.ndarray = packed["uncertainty"]  # type: ignore[assignment]
        c_hat: np.ndarray = packed["cost_usd_hat"]  # type: ignore[assignment]
        l_hat: np.ndarray = packed["latency_ms_hat"]  # type: ignore[assignment]
        ood_mat: np.ndarray = packed["ood"]  # type: ignore[assignment]
        lcb: np.ndarray | None = packed["quality_lcb"]  # type: ignore[assignment]
        fp: np.ndarray | None = packed["failure_prob"]  # type: ignore[assignment]
        epi: np.ndarray | None = packed["epistemic"]  # type: ignore[assignment]

        return self._run_selection(
            q_hat,
            c_hat,
            l_hat,
            unc_std,
            quality_lcb=lcb,
            failure_prob=fp,
            ood_query=ood_mat[:, 0],
            epistemic=epi,
            available_mask=available_mask,
            rate_limit_remaining=rate_limit_remaining,
            model_ids=model_ids,
        )

    def decide(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        *,
        uncertainty: UncertaintyBundle | None = None,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
        model_ids: list[str] | None = None,
    ) -> RoutingDecision:
        """Vectorized routing decision entrypoint preserving compatibility with array pipelines."""
        unc_std = (
            uncertainty.total_std
            if uncertainty is not None
            else np.zeros_like(quality_hat, dtype=np.float32)
        )
        return self._run_selection(
            quality_hat,
            cost_usd_hat,
            latency_ms_hat,
            unc_std,
            quality_lcb=uncertainty.quality_lcb if uncertainty is not None else None,
            failure_prob=uncertainty.failure_prob if uncertainty is not None else None,
            ood_query=uncertainty.ood_query if uncertainty is not None else None,
            epistemic=uncertainty.epistemic if uncertainty is not None else None,
            available_mask=available_mask,
            rate_limit_remaining=rate_limit_remaining,
            model_ids=model_ids,
        )

    def _run_selection(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        quality_lcb: np.ndarray | None,
        failure_prob: np.ndarray | None,
        ood_query: np.ndarray | None,
        epistemic: np.ndarray | None,
        available_mask: np.ndarray | None,
        rate_limit_remaining: np.ndarray | None,
        model_ids: list[str] | None,
    ) -> RoutingDecision:
        chosen, abstained, escalated, masked_utility = self.policy.select(
            quality_hat,
            cost_usd_hat,
            latency_ms_hat,
            uncertainty_std,
            constraints=self.constraints,
            utility_fn=self.utility_fn,
            quality_lcb=quality_lcb,
            failure_prob=failure_prob,
            ood_query=ood_query,
            epistemic=epistemic,
            available_mask=available_mask,
            rate_limit_remaining=rate_limit_remaining,
            model_ids=model_ids,
        )
        n_q = len(chosen)
        safe_c = np.maximum(chosen, 0)
        rows = np.arange(n_q)
        exp_q = np.where(abstained, 0.0, quality_hat[rows, safe_c]).astype(np.float32)
        exp_c = np.where(abstained, 0.0, cost_usd_hat[rows, safe_c]).astype(np.float32)
        exp_l = np.where(abstained, 0.0, latency_ms_hat[rows, safe_c]).astype(np.float32)
        chosen_ids = (
            [None if abstained[i] else model_ids[int(chosen[i])] for i in range(n_q)]
            if model_ids is not None
            else None
        )
        return RoutingDecision(
            chosen_model_idx=chosen,
            abstained=abstained,
            escalated=escalated,
            expected_quality=exp_q,
            expected_cost_usd=exp_c,
            expected_latency_ms=exp_l,
            utility_scores=masked_utility,
            chosen_model_ids=chosen_ids,
        )
