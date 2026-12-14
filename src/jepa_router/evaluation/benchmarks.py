"""Reusable evaluation helpers for IID, label-efficiency, shift, and risk-aware benchmarks."""

from __future__ import annotations

from typing import Any

import numpy as np

from jepa_router.data.schemas import RoutingDataset
from jepa_router.evaluation.metrics import (
    compute_pareto_curve,
    compute_regret,
    evaluate_router_predictions,
)
from jepa_router.losses.jepa_losses import JEPAPretrainObjective
from jepa_router.models.heads import JEPARouterModel
from jepa_router.models.jepa import JEPABackbone
from jepa_router.models.trainer import train_jepa_stage1, train_jepa_stage2


def matrix_meta_for_dataset(dataset: RoutingDataset, qids: np.ndarray) -> np.ndarray | None:
    """Extract query-aligned pre-invocation feature matrix if present."""
    if not dataset.records or "pre_invocation_features" not in dataset.records[0].metadata:
        return None
    by_q = {
        r.query_id: r.metadata["pre_invocation_features"]
        for r in dataset.records
        if "pre_invocation_features" in r.metadata
    }
    if len(by_q) != len(qids):
        return None
    return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)


def train_jepa_router(
    pretrain_ds: RoutingDataset,
    sup_ds: RoutingDataset,
    model_ids: list[str],
    *,
    predictor_type: str = "film",
    probabilistic_mode: str = "ensemble",
    regularizer: str = "vicreg",
    model_repr_type: str = "hybrid",
    pretrain_epochs: int = 12,
    stage2_steps: int = 350,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    ensemble_size: int = 4,
    seed: int = 0,
    device: str = "cpu",
) -> JEPARouterModel:
    """End-to-end two-stage training helper for the proposed JEPA router."""
    q_dim = pretrain_ds.records[0].query_embedding.shape[0]
    r_dim = pretrain_ds.records[0].response_embedding.shape[0]
    meta_dim = 4 if "pre_invocation_features" in pretrain_ds.records[0].metadata else 0

    backbone = JEPABackbone(
        num_models=len(model_ids),
        query_dim=q_dim,
        response_dim=r_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        meta_dim=meta_dim,
        model_emb_dim=24,
        model_repr_type=model_repr_type,  # type: ignore[arg-type]
        predictor_type=predictor_type,    # type: ignore[arg-type]
        probabilistic_mode=probabilistic_mode,  # type: ignore[arg-type]
        ensemble_size=ensemble_size,
    )
    pred_loss = "nll" if probabilistic_mode in {"gaussian", "mixture"} else "mse"
    obj = JEPAPretrainObjective(
        prediction_loss=pred_loss,
        regularizer=regularizer,  # type: ignore[arg-type]
        reg_weight=0.15,
    )
    train_jepa_stage1(
        backbone,
        pretrain_ds,
        model_ids,
        obj,
        epochs=pretrain_epochs,
        batch_size=128,
        device=device,
        seed=seed,
    )
    router = JEPARouterModel(backbone, head_hidden_dim=96, num_quality_heads=ensemble_size)
    train_jepa_stage2(
        router,
        sup_ds,
        model_ids,
        steps=stage2_steps,
        batch_size=128,
        device=device,
        seed=seed,
    )
    return router


def evaluate_predictions_on_dataset(
    q_hat: np.ndarray,
    eval_ds: RoutingDataset,
    model_ids: list[str],
    *,
    cost_hat: np.ndarray | None = None,
    latency_hat: np.ndarray | None = None,
    budget_points_usd: tuple[float, float] = (0.0005, 0.0015),
) -> dict[str, Any]:
    """Evaluate (N, M) predicted quality scores against ground-truth RoutingDataset."""
    mat = eval_ds.to_query_matrix(model_ids)
    metrics = evaluate_router_predictions(
        q_hat,
        mat["quality"],
        mat["cost_usd"],
        mat["latency_ms"],
        cost_hat=cost_hat,
        latency_hat=latency_hat,
        budget_points_usd=budget_points_usd,
    )
    curve = compute_pareto_curve(q_hat, mat["quality"], mat["cost_usd"], cost_hat=cost_hat)
    return {"metrics": metrics, "pareto_curve": curve}
