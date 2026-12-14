"""Cost-, quality-, latency-, and risk-aware routing decision engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_router.config import RoutingConfig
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


class RoutingEngine:
    """Selects optimal candidate LLMs under budget, quality, latency, and risk constraints."""

    def __init__(self, config: RoutingConfig | None = None) -> None:
        self.config = config or RoutingConfig()

    def decide(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        *,
        uncertainty: UncertaintyBundle | None = None,
        available_mask: np.ndarray | None = None,
        rate_limit_remaining: np.ndarray | None = None,
    ) -> RoutingDecision:
        """Select optimal models per query honoring feasibility, risk, cascades, and abstention."""
        n_q, n_m = quality_hat.shape
        cfg = self.config

        feasible = np.ones((n_q, n_m), dtype=bool)
        if available_mask is not None:
            av = np.asarray(available_mask, dtype=bool)
            feasible &= av[None, :] if av.ndim == 1 else av
        if rate_limit_remaining is not None:
            rl = np.asarray(rate_limit_remaining)
            feasible &= (rl > 0)[None, :] if rl.ndim == 1 else (rl > 0)

        if cfg.max_cost_usd is not None:
            feasible &= cost_usd_hat <= cfg.max_cost_usd
        if cfg.max_latency_ms is not None:
            feasible &= latency_ms_hat <= cfg.max_latency_ms

        risk_term = np.zeros((n_q, n_m), dtype=np.float32)
        if uncertainty is not None:
            risk_term = uncertainty.total_std
            if cfg.min_quality_lcb is not None:
                lcb = (
                    uncertainty.quality_lcb
                    if uncertainty.quality_lcb is not None
                    else np.clip(quality_hat - 1.645 * uncertainty.total_std, 0.0, 1.0)
                )
                feasible &= lcb >= cfg.min_quality_lcb
        elif cfg.min_quality_lcb is not None:
            feasible &= quality_hat >= cfg.min_quality_lcb

        utility = (
            quality_hat
            - cfg.cost_weight * cost_usd_hat
            - cfg.risk_weight * risk_term
            - cfg.latency_weight * (latency_ms_hat / 1000.0)
        ).astype(np.float32)

        masked_utility = np.where(feasible, utility, -np.inf)
        chosen = masked_utility.argmax(axis=1).astype(np.int64)
        abstained = ~feasible.any(axis=1)

        if uncertainty is not None:
            if cfg.ood_abstain_threshold is not None:
                abstained |= uncertainty.ood_query > cfg.ood_abstain_threshold
            if cfg.epistemic_abstain_threshold is not None:
                row_idx = np.arange(n_q)
                chosen_epi = uncertainty.epistemic[row_idx, np.maximum(chosen, 0)]
                abstained |= chosen_epi > cfg.epistemic_abstain_threshold

        # Optional cascaded escalation: try cheapest feasible model if confident; else escalate
        escalated = np.zeros(n_q, dtype=bool)
        if cfg.enable_cascade:
            cheapest_costs = np.where(feasible, cost_usd_hat, np.inf)
            cheapest_idx = cheapest_costs.argmin(axis=1)
            row_idx = np.arange(n_q)
            if uncertainty is not None and uncertainty.failure_prob is not None:
                conf = 1.0 - uncertainty.failure_prob[row_idx, cheapest_idx]
            else:
                conf = quality_hat[row_idx, cheapest_idx]

            use_cheap = (~abstained) & (conf >= cfg.cascade_confidence_threshold)
            need_esc = (~abstained) & (~use_cheap)
            # For non-confident queries, pick highest risk-adjusted quality feasible model
            esc_scores = np.where(feasible, quality_hat - cfg.risk_weight * risk_term, -np.inf)
            esc_idx = esc_scores.argmax(axis=1)
            chosen = np.where(use_cheap, cheapest_idx, np.where(need_esc, esc_idx, chosen))
            escalated = need_esc & (esc_idx != cheapest_idx)

        chosen = np.where(abstained, -1, chosen)
        safe_c = np.maximum(chosen, 0)
        rows = np.arange(n_q)
        exp_q = np.where(abstained, 0.0, quality_hat[rows, safe_c]).astype(np.float32)
        exp_c = np.where(abstained, 0.0, cost_usd_hat[rows, safe_c]).astype(np.float32)
        exp_l = np.where(abstained, 0.0, latency_ms_hat[rows, safe_c]).astype(np.float32)

        return RoutingDecision(
            chosen_model_idx=chosen,
            abstained=abstained,
            escalated=escalated,
            expected_quality=exp_q,
            expected_cost_usd=exp_c,
            expected_latency_ms=exp_l,
            utility_scores=masked_utility,
        )
