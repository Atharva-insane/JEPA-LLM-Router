"""Composable routing policies operating purely on standardized predictions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from jepa_router.decision.constraints import RoutingConstraints, evaluate_abstention, evaluate_feasibility
from jepa_router.decision.utility import LinearRiskUtility, UtilityFunction


class RoutingPolicy(ABC):
    """Selects model indices from standardized predictions, constraints, and utility."""

    @abstractmethod
    def select(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        constraints: RoutingConstraints,
        utility_fn: UtilityFunction,
        quality_lcb: np.ndarray | None = None,
        failure_prob: np.ndarray | None = None,
        ood_query: np.ndarray | None = None,
        epistemic: np.ndarray | None = None,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
        model_ids: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (chosen_idx, abstained, escalated, masked_utility)."""


class ConstrainedUtilityPolicy(RoutingPolicy):
    """Single-step constrained utility maximization with OOD/epistemic abstention."""

    def select(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        constraints: RoutingConstraints,
        utility_fn: UtilityFunction,
        quality_lcb: np.ndarray | None = None,
        failure_prob: np.ndarray | None = None,
        ood_query: np.ndarray | None = None,
        epistemic: np.ndarray | None = None,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
        model_ids: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del failure_prob
        feasible = evaluate_feasibility(
            quality_hat,
            cost_usd_hat,
            latency_ms_hat,
            uncertainty_std,
            constraints,
            quality_lcb=quality_lcb,
            available_mask=available_mask,
            rate_limit_remaining=rate_limit_remaining,
            model_ids=model_ids,
        )
        utility = utility_fn.score_matrix(
            quality_hat, cost_usd_hat, latency_ms_hat, uncertainty_std, quality_lcb=quality_lcb
        )
        masked_utility = np.where(feasible, utility, -np.inf)
        chosen = masked_utility.argmax(axis=1).astype(np.int64)
        abstained = evaluate_abstention(
            feasible, chosen, constraints, ood_query=ood_query, epistemic=epistemic
        )
        escalated = np.zeros(len(chosen), dtype=bool)
        chosen = np.where(abstained, -1, chosen)
        return chosen, abstained, escalated, masked_utility


class CascadeRoutingPolicy(RoutingPolicy):
    """Cascaded escalation: routes to cheapest feasible model if confident; else escalates."""

    def __init__(self, confidence_threshold: float = 0.85, risk_weight: float = 0.5) -> None:
        self.confidence_threshold = confidence_threshold
        self.risk_weight = risk_weight

    def select(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        constraints: RoutingConstraints,
        utility_fn: UtilityFunction,
        quality_lcb: np.ndarray | None = None,
        failure_prob: np.ndarray | None = None,
        ood_query: np.ndarray | None = None,
        epistemic: np.ndarray | None = None,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
        model_ids: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feasible = evaluate_feasibility(
            quality_hat,
            cost_usd_hat,
            latency_ms_hat,
            uncertainty_std,
            constraints,
            quality_lcb=quality_lcb,
            available_mask=available_mask,
            rate_limit_remaining=rate_limit_remaining,
            model_ids=model_ids,
        )
        utility = utility_fn.score_matrix(
            quality_hat, cost_usd_hat, latency_ms_hat, uncertainty_std, quality_lcb=quality_lcb
        )
        masked_utility = np.where(feasible, utility, -np.inf)
        base_chosen = masked_utility.argmax(axis=1).astype(np.int64)
        abstained = evaluate_abstention(
            feasible, base_chosen, constraints, ood_query=ood_query, epistemic=epistemic
        )

        n_q = len(quality_hat)
        row_idx = np.arange(n_q)
        cheapest_costs = np.where(feasible, cost_usd_hat, np.inf)
        cheapest_idx = cheapest_costs.argmin(axis=1)

        if failure_prob is not None:
            conf = 1.0 - failure_prob[row_idx, cheapest_idx]
        else:
            conf = quality_hat[row_idx, cheapest_idx]

        use_cheap = (~abstained) & (conf >= self.confidence_threshold)
        need_esc = (~abstained) & (~use_cheap)

        rw = getattr(utility_fn, "risk_weight", self.risk_weight)
        esc_scores = np.where(feasible, quality_hat - rw * uncertainty_std, -np.inf)
        esc_idx = esc_scores.argmax(axis=1)

        chosen = np.where(use_cheap, cheapest_idx, np.where(need_esc, esc_idx, base_chosen))
        escalated = need_esc & (esc_idx != cheapest_idx)
        chosen = np.where(abstained, -1, chosen)
        return chosen, abstained, escalated, masked_utility
