"""Downstream Stage-2 supervised training (quality, ranking, cost, latency, calibration)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from jepa_router.data.schemas import RoutingDataset
from jepa_router.losses.jepa_losses import pairwise_ranking_loss, supervised_quality_loss
from jepa_router.models.heads import JEPARouterModel
from jepa_router.models.jepa import extract_query_meta_tensor
from jepa_router.uncertainty.calibration import FailureRiskCalibrator, SplitConformalCalibrator
from jepa_router.uncertainty.estimators import UncertaintyDecomposer
from jepa_router.utils.logging import ExperimentTracker


@dataclass
class DownstreamCalibrationArtifacts:
    """OOD detector and held-out calibration objects produced after Stage-2 training."""

    decomposer: UncertaintyDecomposer
    conformal: SplitConformalCalibrator
    failure_calibrator: FailureRiskCalibrator
    train_time_sec: float


def _extract_query_group_ids(dataset: RoutingDataset) -> torch.Tensor:
    qid_map: dict[str, int] = {}
    out: list[int] = []
    for rec in dataset.records:
        if rec.query_id not in qid_map:
            qid_map[rec.query_id] = len(qid_map)
        out.append(qid_map[rec.query_id])
    return torch.tensor(out, dtype=torch.long)


def _heteroscedastic_quality_nll(probs: torch.Tensor, var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL on predicted quality probabilities for aleatoric variance learning."""
    var_safe = var.clamp(min=1e-4)
    return 0.5 * (torch.log(var_safe) + ((probs - target) ** 2) / var_safe).mean()


class DownstreamTrainer:
    """Trains quality, ranking, cost, and latency heads strictly on predicted latents."""

    def __init__(
        self,
        router: JEPARouterModel,
        *,
        freeze_backbone: bool = True,
        steps: int = 400,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        quality_loss_type: Literal["bce", "mse", "huber"] = "bce",
        ranking_weight: float = 0.25,
        ranking_margin: float = 0.05,
        heteroscedastic_weight: float = 0.05,
        bootstrap_heads: bool = True,
        device: str = "cpu",
        seed: int = 0,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.router = router
        self.freeze_backbone = freeze_backbone
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.quality_loss_type = quality_loss_type
        self.ranking_weight = ranking_weight
        self.ranking_margin = ranking_margin
        self.heteroscedastic_weight = heteroscedastic_weight
        self.bootstrap_heads = bootstrap_heads
        self.device = device
        self.seed = seed
        self.tracker = tracker

    def fit(self, labelled_dataset: RoutingDataset, model_ids: list[str]) -> dict[str, list[float]]:
        """Train downstream heads using predicted s_y_hat (never ground-truth s_y)."""
        labelled = labelled_dataset.filter_labelled()
        if len(labelled) == 0:
            raise ValueError("train_jepa_stage2 requires at least one record with non-null quality.")

        torch_device = torch.device(self.device)
        self.router.to(torch_device)
        self.router.backbone.populate_model_profiles(labelled.registry, model_ids, None)

        arrays = labelled.to_long_arrays(model_ids)
        q_t = torch.from_numpy(arrays["query_emb"]).float()
        m_t = torch.from_numpy(arrays["model_idx"]).long()
        y_t = torch.from_numpy(arrays["quality"]).float()
        c_t = torch.from_numpy(arrays["cost_usd"]).float()
        l_t = torch.from_numpy(arrays["latency_ms"]).float()
        g_t = _extract_query_group_ids(labelled)
        meta_t = (
            extract_query_meta_tensor(labelled)
            if self.router.backbone.context_encoder.meta_dim > 0
            else None
        )

        if self.freeze_backbone:
            for p in self.router.backbone.parameters():
                p.requires_grad_(False)
            self.router.backbone.eval()
            with torch.no_grad():
                q_all = q_t.to(torch_device)
                m_all = m_t.to(torch_device)
                meta_all = meta_t.to(torch_device) if meta_t is not None else None
                cached_sx = self.router.backbone.encode_context(q_all, query_meta=meta_all)
                cached_em = self.router.backbone.encode_model(m_all)
                if hasattr(self.router.backbone.predictor, "forward_members"):
                    cached_sy_members = [
                        m.mean for m in self.router.backbone.predictor.forward_members(cached_sx, cached_em)
                    ]
                else:
                    cached_sy_members = [self.router.backbone.predict(cached_sx, cached_em).mean]
        else:
            cached_sx = None
            cached_em = None
            cached_sy_members = []

        params: list[torch.nn.Parameter] = list(self.router.quality_heads.parameters()) + list(
            self.router.cost_latency_head.parameters()
        )
        if not self.freeze_backbone:
            params.extend(self.router.backbone.online_parameters())

        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.seed)

        n_rows = len(q_t)
        num_heads = len(self.router.quality_heads)
        head_indices: list[np.ndarray] = []
        for _ in range(num_heads):
            if self.bootstrap_heads and num_heads > 1 and n_rows > 10:
                head_indices.append(rng.integers(0, n_rows, size=n_rows))
            else:
                head_indices.append(np.arange(n_rows))

        history: dict[str, list[float]] = {"quality_loss": [], "cost_lat_loss": []}
        bs = min(self.batch_size, n_rows)

        for step in range(self.steps):
            self.router.train()
            if self.freeze_backbone:
                self.router.backbone.eval()

            optimizer.zero_grad(set_to_none=True)

            b_idx = rng.integers(0, n_rows, size=bs)
            yb = y_t[b_idx].to(torch_device)
            cb = c_t[b_idx].to(torch_device)
            lb = l_t[b_idx].to(torch_device)
            gb = g_t[b_idx].to(torch_device)

            if self.freeze_backbone:
                assert cached_sx is not None and cached_em is not None
                pred_cost_usd, pred_latency_ms = self.router.cost_latency_head(
                    cached_sx[b_idx], cached_em[b_idx]
                )
                out = None
            else:
                qb = q_t[b_idx].to(torch_device)
                mb = m_t[b_idx].to(torch_device)
                metab = meta_t[b_idx].to(torch_device) if meta_t is not None else None
                out = self.router.forward_quality_members(qb, mb, query_meta=metab)
                pred_cost_usd = out["pred_cost_usd"]
                pred_latency_ms = out["pred_latency_ms"]

            cost_loss = torch.nn.functional.mse_loss(
                torch.log1p(pred_cost_usd * 1e3), torch.log1p(cb * 1e3)
            )
            lat_loss = torch.nn.functional.mse_loss(
                torch.log1p(pred_latency_ms / 100.0), torch.log1p(lb / 100.0)
            )
            cl_loss = cost_loss + lat_loss

            q_loss_total = yb.new_tensor(0.0)
            for h_idx, qh in enumerate(self.router.quality_heads):
                if self.freeze_backbone:
                    assert cached_sx is not None and cached_em is not None
                    hb_idx = (
                        rng.choice(head_indices[h_idx], size=bs, replace=True)
                        if (self.bootstrap_heads and num_heads > 1 and n_rows > 10)
                        else b_idx
                    )
                    hy = y_t[hb_idx].to(torch_device)
                    hg = g_t[hb_idx].to(torch_device)
                    sy_mem = cached_sy_members[h_idx % len(cached_sy_members)]
                    logit, q_var = qh(cached_sx[hb_idx], sy_mem[hb_idx], cached_em[hb_idx])
                elif self.bootstrap_heads and num_heads > 1 and n_rows > 10:
                    hb_idx = rng.choice(head_indices[h_idx], size=bs, replace=True)
                    hq = q_t[hb_idx].to(torch_device)
                    hm = m_t[hb_idx].to(torch_device)
                    hy = y_t[hb_idx].to(torch_device)
                    hg = g_t[hb_idx].to(torch_device)
                    hmeta = meta_t[hb_idx].to(torch_device) if meta_t is not None else None
                    hsx = self.router.backbone.encode_context(hq, query_meta=hmeta)
                    hem = self.router.backbone.encode_model(hm)
                    hlat = self.router.backbone.predict(hsx, hem)
                    logit, q_var = qh(hsx, hlat.mean, hem)
                else:
                    assert out is not None
                    logit = out["logits_members"][h_idx]
                    q_var = out["quality_alea_var"] if h_idx == 0 else qh(out["sx"], out["sy_hat"], out["em"])[1]
                    hy, hg = yb, gb

                probs = torch.sigmoid(logit)
                base_q = supervised_quality_loss(
                    logit, hy, loss_type=self.quality_loss_type, from_logits=True
                )
                het_q = (
                    _heteroscedastic_quality_nll(probs.detach(), q_var, hy)
                    if self.heteroscedastic_weight > 0
                    else 0.0
                )
                rank_q = (
                    pairwise_ranking_loss(probs, hy, hg, margin=self.ranking_margin)
                    if self.ranking_weight > 0
                    else 0.0
                )
                q_loss_total = q_loss_total + (
                    base_q + self.heteroscedastic_weight * het_q + self.ranking_weight * rank_q
                )

            q_loss_total = q_loss_total / max(1, num_heads)
            total = q_loss_total + 0.1 * cl_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()

            history["quality_loss"].append(float(q_loss_total.detach()))
            history["cost_lat_loss"].append(float(cl_loss.detach()))
            if self.tracker is not None and (step + 1) % 50 == 0:
                self.tracker.log_metrics(
                    "stage2",
                    step + 1,
                    {"quality_loss": history["quality_loss"][-1], "cost_lat_loss": history["cost_lat_loss"][-1]},
                )

        return history


def fit_calibration_and_ood(
    router: JEPARouterModel,
    *,
    ood_fit_ds: RoutingDataset,
    cal_ds: RoutingDataset,
    model_ids: list[str],
    ood_method: Literal["mahalanobis", "knn_cosine", "hybrid"] = "hybrid",
    ood_shrinkage: float = 1e-2,
    conformal_alpha: float = 0.10,
    failure_threshold: float = 0.15,
    device: str = "cpu",
) -> DownstreamCalibrationArtifacts:
    """Fit OOD density on training latents and conformal/failure calibrators strictly on `cal`."""
    t0 = time.perf_counter()
    ood_mat = ood_fit_ds.to_query_matrix(model_ids)
    cal_mat = cal_ds.to_query_matrix(model_ids)

    ood_pred = router.predict_all_models(
        ood_mat["query_emb"], query_meta=ood_mat.get("query_meta"), device=device
    )
    cal_pred = router.predict_all_models(
        cal_mat["query_emb"], query_meta=cal_mat.get("query_meta"), device=device
    )

    decomp = UncertaintyDecomposer(ood_method=ood_method, ood_shrinkage=ood_shrinkage).fit_ood(
        ood_pred.sx,
        query_emb_train=ood_mat["query_emb"],
        split_name=ood_fit_ds.split_name,
    )
    cal_unc = decomp.decompose(cal_pred, query_emb=cal_mat["query_emb"])

    conformal = SplitConformalCalibrator(alpha=conformal_alpha).fit(
        cal_mat["quality"], cal_pred.quality_mean, cal_unc.total_std, split_name=cal_ds.split_name
    )
    failure_cal = FailureRiskCalibrator(failure_threshold=failure_threshold).fit(
        cal_mat["quality"], cal_pred.quality_mean, cal_unc, split_name=cal_ds.split_name
    )
    return DownstreamCalibrationArtifacts(
        decomposer=decomp,
        conformal=conformal,
        failure_calibrator=failure_cal,
        train_time_sec=float(time.perf_counter() - t0),
    )


def train_jepa_stage2(
    router: JEPARouterModel,
    labelled_dataset: RoutingDataset,
    model_ids: list[str],
    *,
    freeze_backbone: bool = True,
    steps: int = 400,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    quality_loss_type: Literal["bce", "mse", "huber"] = "bce",
    ranking_weight: float = 0.25,
    ranking_margin: float = 0.05,
    heteroscedastic_weight: float = 0.05,
    bootstrap_heads: bool = True,
    device: str = "cpu",
    seed: int = 0,
    tracker: ExperimentTracker | None = None,
) -> dict[str, list[float]]:
    """Train quality, ranking, and cost/latency heads strictly on predicted latents s_y_hat."""
    return DownstreamTrainer(
        router,
        freeze_backbone=freeze_backbone,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        quality_loss_type=quality_loss_type,
        ranking_weight=ranking_weight,
        ranking_margin=ranking_margin,
        heteroscedastic_weight=heteroscedastic_weight,
        bootstrap_heads=bootstrap_heads,
        device=device,
        seed=seed,
        tracker=tracker,
    ).fit(labelled_dataset, model_ids)


def train_supervised_same_arch(
    router: JEPARouterModel,
    labelled_dataset: RoutingDataset,
    model_ids: list[str],
    *,
    steps: int = 800,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    quality_loss_type: Literal["bce", "mse", "huber"] = "bce",
    ranking_weight: float = 0.25,
    device: str = "cpu",
    seed: int = 0,
    tracker: ExperimentTracker | None = None,
) -> dict[str, list[float]]:
    """Train identical JEPA architecture end-to-end on quality labels ONLY (no Stage-1 JEPA)."""
    router.backbone.populate_model_profiles(labelled_dataset.registry, model_ids, None)
    return train_jepa_stage2(
        router,
        labelled_dataset,
        model_ids,
        freeze_backbone=False,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        quality_loss_type=quality_loss_type,
        ranking_weight=ranking_weight,
        bootstrap_heads=True,
        device=device,
        seed=seed,
        tracker=tracker,
    )
