"""Feasibility constraints and abstention guards decoupled from JEPA internals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_router.config import RoutingConfig


@dataclass
class RoutingConstraints:
    """Explicit operational, economic, and safety constraints per routing request."""

    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    min_quality_lcb: float | None = None
    ood_abstain_threshold: float | None = None
    epistemic_abstain_threshold: float | None = None
    allowed_model_ids: tuple[str, ...] | None = None

    @classmethod
    def from_routing_config(cls, cfg: RoutingConfig) -> "RoutingConstraints":
        return cls(
            max_cost_usd=cfg.max_cost_usd,
            max_latency_ms=cfg.max_latency_ms,
            min_quality_lcb=cfg.min_quality_lcb,
            ood_abstain_threshold=cfg.ood_abstain_threshold,
            epistemic_abstain_threshold=cfg.epistemic_abstain_threshold,
        )


def evaluate_feasibility(
    quality_hat: np.ndarray,
    cost_usd_hat: np.ndarray,
    latency_ms_hat: np.ndarray,
    uncertainty_std: np.ndarray,
    constraints: RoutingConstraints,
    *,
    quality_lcb: np.ndarray | None = None,
    available_mask: np.ndarray | None = None,
    rate_limit_remaining: np.ndarray | None = None,
    model_ids: list[str] | None = None,
) -> np.ndarray:
    """Return boolean (N, M) mask of models satisfying all operational and quality constraints."""
    n_q, n_m = quality_hat.shape
    feasible = np.ones((n_q, n_m), dtype=bool)

    if constraints.allowed_model_ids is not None and model_ids is not None:
        allowed_set = set(constraints.allowed_model_ids)
        allowed_mask = np.array([m in allowed_set for m in model_ids], dtype=bool)
        feasible &= allowed_mask[None, :]

    if available_mask is not None:
        av = np.asarray(available_mask, dtype=bool)
        feasible &= av[None, :] if av.ndim == 1 else av

    if rate_limit_remaining is not None:
        rl = np.asarray(rate_limit_remaining)
        feasible &= (rl > 0)[None, :] if rl.ndim == 1 else (rl > 0)

    if constraints.max_cost_usd is not None:
        feasible &= cost_usd_hat <= constraints.max_cost_usd
    if constraints.max_latency_ms is not None:
        feasible &= latency_ms_hat <= constraints.max_latency_ms

    if constraints.min_quality_lcb is not None:
        if quality_lcb is not None:
            lcb = quality_lcb
        elif np.any(uncertainty_std > 0):
            lcb = np.clip(quality_hat - 1.645 * uncertainty_std, 0.0, 1.0)
        else:
            lcb = quality_hat
        feasible &= lcb >= constraints.min_quality_lcb

    return feasible


def evaluate_abstention(
    feasible: np.ndarray,
    chosen: np.ndarray,
    constraints: RoutingConstraints,
    *,
    ood_query: np.ndarray | None = None,
    epistemic: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean (N,) mask indicating queries where routing should abstain."""
    abstained = ~feasible.any(axis=1)
    if ood_query is not None and constraints.ood_abstain_threshold is not None:
        abstained |= ood_query > constraints.ood_abstain_threshold
    if epistemic is not None and constraints.epistemic_abstain_threshold is not None:
        row_idx = np.arange(len(chosen))
        chosen_epi = epistemic[row_idx, np.maximum(chosen, 0)]
        abstained |= chosen_epi > constraints.epistemic_abstain_threshold
    return abstained
