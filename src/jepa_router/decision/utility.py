"""Standardized ModelPrediction interface and configurable utility functions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from jepa_router.models.heads import RouterPredictionBatch
from jepa_router.uncertainty.estimators import UncertaintyBundle


@dataclass
class ModelPrediction:
    """Standardized model-agnostic prediction consumed by the decision layer."""

    model_id: str
    predicted_quality: float
    quality_uncertainty: float
    predicted_cost: float
    predicted_latency: float
    ood_score: float
    quality_lcb: float | None = None
    failure_prob: float | None = None
    aleatoric_uncertainty: float | None = None
    epistemic_uncertainty: float | None = None


def predictions_from_matrices(
    model_ids: list[str],
    quality_hat: np.ndarray,
    cost_usd_hat: np.ndarray,
    latency_ms_hat: np.ndarray,
    *,
    uncertainty: UncertaintyBundle | None = None,
) -> list[list[ModelPrediction]]:
    """Convert vectorized (N, M) prediction arrays into per-query ModelPrediction lists."""
    n_q, n_m = quality_hat.shape
    if len(model_ids) != n_m:
        raise ValueError(f"len(model_ids)={len(model_ids)} does not match columns={n_m}.")

    batch_out: list[list[ModelPrediction]] = []
    for i in range(n_q):
        row: list[ModelPrediction] = []
        for j, mid in enumerate(model_ids):
            if uncertainty is not None:
                tot = float(uncertainty.total_std[i, j])
                ood = float(uncertainty.ood[i, j])
                lcb = float(uncertainty.quality_lcb[i, j]) if uncertainty.quality_lcb is not None else None
                fprob = float(uncertainty.failure_prob[i, j]) if uncertainty.failure_prob is not None else None
                alea = float(uncertainty.aleatoric[i, j])
                epi = float(uncertainty.epistemic[i, j])
            else:
                tot, ood, lcb, fprob, alea, epi = 0.0, 0.0, None, None, None, None
            row.append(
                ModelPrediction(
                    model_id=mid,
                    predicted_quality=float(quality_hat[i, j]),
                    quality_uncertainty=tot,
                    predicted_cost=float(cost_usd_hat[i, j]),
                    predicted_latency=float(latency_ms_hat[i, j]),
                    ood_score=ood,
                    quality_lcb=lcb,
                    failure_prob=fprob,
                    aleatoric_uncertainty=alea,
                    epistemic_uncertainty=epi,
                )
            )
        batch_out.append(row)
    return batch_out


def predictions_from_jepa_batch(
    model_ids: list[str],
    batch: RouterPredictionBatch,
    uncertainty: UncertaintyBundle | None = None,
) -> list[list[ModelPrediction]]:
    """Adapter converting JEPA-specific RouterPredictionBatch to standardized ModelPredictions."""
    return predictions_from_matrices(
        model_ids,
        batch.quality_mean,
        batch.pred_cost_usd,
        batch.pred_latency_ms,
        uncertainty=uncertainty,
    )


def predictions_to_arrays(
    predictions: list[list[ModelPrediction]],
) -> dict[str, np.ndarray | list[str] | None]:
    """Pack per-query ModelPrediction lists into vectorized (N, M) arrays."""
    if not predictions:
        raise ValueError("predictions must be non-empty.")
    model_ids = [p.model_id for p in predictions[0]]
    n_q, n_m = len(predictions), len(model_ids)

    q = np.zeros((n_q, n_m), dtype=np.float32)
    u = np.zeros((n_q, n_m), dtype=np.float32)
    c = np.zeros((n_q, n_m), dtype=np.float32)
    lat = np.zeros((n_q, n_m), dtype=np.float32)
    ood = np.zeros((n_q, n_m), dtype=np.float32)
    has_lcb = all(p.quality_lcb is not None for row in predictions for p in row)
    has_fp = all(p.failure_prob is not None for row in predictions for p in row)
    has_epi = all(p.epistemic_uncertainty is not None for row in predictions for p in row)

    lcb = np.zeros((n_q, n_m), dtype=np.float32) if has_lcb else None
    fp = np.zeros((n_q, n_m), dtype=np.float32) if has_fp else None
    epi = np.zeros((n_q, n_m), dtype=np.float32) if has_epi else None

    for i, row in enumerate(predictions):
        for j, pred in enumerate(row):
            q[i, j] = pred.predicted_quality
            u[i, j] = pred.quality_uncertainty
            c[i, j] = pred.predicted_cost
            lat[i, j] = pred.predicted_latency
            ood[i, j] = pred.ood_score
            if lcb is not None and pred.quality_lcb is not None:
                lcb[i, j] = pred.quality_lcb
            if fp is not None and pred.failure_prob is not None:
                fp[i, j] = pred.failure_prob
            if epi is not None and pred.epistemic_uncertainty is not None:
                epi[i, j] = pred.epistemic_uncertainty

    return {
        "model_ids": model_ids,
        "quality_hat": q,
        "uncertainty": u,
        "cost_usd_hat": c,
        "latency_ms_hat": lat,
        "ood": ood,
        "quality_lcb": lcb,
        "failure_prob": fp,
        "epistemic": epi,
    }


class UtilityFunction(ABC):
    """Abstract utility scoring model candidates independent of predictor internals."""

    @abstractmethod
    def score_matrix(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        quality_lcb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute utility matrix of shape (N, M) (higher is better)."""


class LinearRiskUtility(UtilityFunction):
    """Standard linear quality-cost-risk-latency trade-off."""

    def __init__(
        self,
        cost_weight: float = 0.3,
        risk_weight: float = 0.5,
        latency_weight: float = 0.0,
    ) -> None:
        self.cost_weight = cost_weight
        self.risk_weight = risk_weight
        self.latency_weight = latency_weight

    def score_matrix(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        quality_lcb: np.ndarray | None = None,
    ) -> np.ndarray:
        del quality_lcb
        return (
            quality_hat
            - self.cost_weight * cost_usd_hat
            - self.risk_weight * uncertainty_std
            - self.latency_weight * (latency_ms_hat / 1000.0)
        ).astype(np.float32)


class LCBRiskUtility(UtilityFunction):
    """Conservative utility using conformal lower confidence bound instead of point quality."""

    def __init__(self, cost_weight: float = 0.3, latency_weight: float = 0.0, z_fallback: float = 1.645) -> None:
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.z_fallback = z_fallback

    def score_matrix(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        quality_lcb: np.ndarray | None = None,
    ) -> np.ndarray:
        q_cons = (
            quality_lcb
            if quality_lcb is not None
            else np.clip(quality_hat - self.z_fallback * uncertainty_std, 0.0, 1.0)
        )
        return (
            q_cons
            - self.cost_weight * cost_usd_hat
            - self.latency_weight * (latency_ms_hat / 1000.0)
        ).astype(np.float32)


class CostEfficiencyUtility(UtilityFunction):
    """Quality-per-dollar style utility with floor protection."""

    def __init__(self, min_cost_floor: float = 1e-5, risk_weight: float = 0.5) -> None:
        self.min_cost_floor = min_cost_floor
        self.risk_weight = risk_weight

    def score_matrix(
        self,
        quality_hat: np.ndarray,
        cost_usd_hat: np.ndarray,
        latency_ms_hat: np.ndarray,
        uncertainty_std: np.ndarray,
        *,
        quality_lcb: np.ndarray | None = None,
    ) -> np.ndarray:
        del latency_ms_hat, quality_lcb
        adj_q = np.maximum(0.0, quality_hat - self.risk_weight * uncertainty_std)
        return (adj_q / np.maximum(cost_usd_hat, self.min_cost_floor)).astype(np.float32)
