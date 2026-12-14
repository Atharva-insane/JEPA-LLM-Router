"""Stage-1 self-supervised JEPA pretraining loop with EMA scheduling and diagnostics."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jepa_router.data.schemas import RoutingDataset
from jepa_router.encoders.target import compute_ema_tau
from jepa_router.losses.diagnostics import compute_representation_diagnostics
from jepa_router.losses.jepa_losses import (
    JEPAPretrainObjective,
    pairwise_ranking_loss,
    supervised_quality_loss,
)
from jepa_router.models.heads import JEPARouterModel
from jepa_router.models.jepa import JEPABackbone, extract_query_meta_tensor
from jepa_router.utils.logging import ExperimentTracker


def train_jepa_stage1(
    model: JEPABackbone,
    pretrain_dataset: RoutingDataset,
    model_ids: list[str],
    objective: JEPAPretrainObjective,
    *,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    ema_tau_start: float = 0.99,
    ema_tau_end: float = 0.999,
    ema_schedule: Literal["constant", "cosine"] = "cosine",
    use_ema: bool = True,
    device: str = "cpu",
    seed: int = 0,
    tracker: ExperimentTracker | None = None,
) -> dict[str, list[float]]:
    """Train JEPA Stage 1 on unlabelled (query, model, response) triplets."""
    torch_device = torch.device(device)
    model.to(torch_device)
    model.populate_model_profiles(pretrain_dataset.registry, model_ids, pretrain_dataset)

    arrays = pretrain_dataset.to_long_arrays(model_ids)
    q_t = torch.from_numpy(arrays["query_emb"]).float()
    m_t = torch.from_numpy(arrays["model_idx"]).long()
    r_t = torch.from_numpy(arrays["response_emb"]).float()
    meta_t = (
        extract_query_meta_tensor(pretrain_dataset)
        if model.context_encoder.meta_dim > 0
        else None
    )

    tensors = [q_t, m_t, r_t] if meta_t is None else [q_t, m_t, r_t, meta_t]
    ds = TensorDataset(*tensors)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.online_parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    global_step = 0

    history: dict[str, list[float]] = {
        "total_loss": [],
        "pred_loss": [],
        "reg_loss": [],
        "mean_std": [],
        "effective_rank": [],
        "isotropy_sv_ratio": [],
        "offdiag_cov_rms": [],
        "mean_norm": [],
    }

    for ep in range(epochs):
        model.train()
        ep_losses: list[dict[str, float]] = []
        for batch in loader:
            if meta_t is None:
                qb, mb, rb = [x.to(torch_device) for x in batch]
                metab = None
            else:
                qb, mb, rb, metab = [x.to(torch_device) for x in batch]

            optimizer.zero_grad(set_to_none=True)
            sx, pred, sy = model.forward_pretrain(qb, mb, rb, query_meta=metab)
            loss, loss_parts = objective(sx, pred, sy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.online_parameters(), max_norm=5.0)
            optimizer.step()

            if use_ema:
                tau = compute_ema_tau(
                    global_step,
                    total_steps,
                    tau_start=ema_tau_start,
                    tau_end=ema_tau_end,
                    schedule=ema_schedule,
                )
                model.ema_step(tau)
            else:
                # Non-EMA ablation: instant copy (tau=0.0)
                model.ema_step(0.0)

            ep_losses.append(loss_parts)
            global_step += 1

        # Epoch diagnostics on a fixed subset of context latents
        model.eval()
        with torch.no_grad():
            n_eval = min(2048, len(q_t))
            q_eval = q_t[:n_eval].to(torch_device)
            meta_eval = meta_t[:n_eval].to(torch_device) if meta_t is not None else None
            sx_eval = model.encode_context(q_eval, query_meta=meta_eval)
            diag = compute_representation_diagnostics(sx_eval)

        mean_parts: dict[str, Any] = {
            k: float(np.mean([row[k] for row in ep_losses])) for k in ("total_loss", "pred_loss", "reg_loss")
        }
        for k, v in mean_parts.items():
            history[k].append(v)
        for k in ("mean_std", "effective_rank", "isotropy_sv_ratio", "offdiag_cov_rms", "mean_norm"):
            history[k].append(diag[k])

        if tracker is not None:
            tracker.log_metrics("stage1", ep + 1, {**mean_parts, **diag})

    return history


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
    labelled = labelled_dataset.filter_labelled()
    if len(labelled) == 0:
        raise ValueError("train_jepa_stage2 requires at least one record with non-null quality.")

    torch_device = torch.device(device)
    router.to(torch_device)
    router.backbone.populate_model_profiles(labelled.registry, model_ids, None)

    arrays = labelled.to_long_arrays(model_ids)
    q_t = torch.from_numpy(arrays["query_emb"]).float()
    m_t = torch.from_numpy(arrays["model_idx"]).long()
    y_t = torch.from_numpy(arrays["quality"]).float()
    c_t = torch.from_numpy(arrays["cost_usd"]).float()
    l_t = torch.from_numpy(arrays["latency_ms"]).float()
    g_t = _extract_query_group_ids(labelled)
    meta_t = (
        extract_query_meta_tensor(labelled)
        if router.backbone.context_encoder.meta_dim > 0
        else None
    )

    if freeze_backbone:
        for p in router.backbone.parameters():
            p.requires_grad_(False)
        router.backbone.eval()
        with torch.no_grad():
            q_all = q_t.to(torch_device)
            m_all = m_t.to(torch_device)
            meta_all = meta_t.to(torch_device) if meta_t is not None else None
            cached_sx = router.backbone.encode_context(q_all, query_meta=meta_all)
            cached_em = router.backbone.model_encoder(m_all)
            if hasattr(router.backbone.predictor, "forward_members"):
                cached_sy_members = [
                    m.mean for m in router.backbone.predictor.forward_members(cached_sx, cached_em)
                ]
            else:
                cached_sy_members = [router.backbone.predictor(cached_sx, cached_em).mean]
    else:
        cached_sx = None
        cached_em = None
        cached_sy_members = []

    params: list[torch.nn.Parameter] = list(router.quality_heads.parameters()) + list(
        router.cost_latency_head.parameters()
    )
    if not freeze_backbone:
        params.extend(router.backbone.online_parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    # Create bootstrap masks per head (diverse empirical subsets for epistemic disagreement)
    n_rows = len(q_t)
    num_heads = len(router.quality_heads)
    head_indices: list[np.ndarray] = []
    for h_idx in range(num_heads):
        if bootstrap_heads and num_heads > 1 and n_rows > 10:
            sub_idx = rng.integers(0, n_rows, size=n_rows)
            head_indices.append(sub_idx)
        else:
            head_indices.append(np.arange(n_rows))

    history: dict[str, list[float]] = {"quality_loss": [], "cost_lat_loss": []}
    bs = min(batch_size, n_rows)

    for step in range(steps):
        router.train()
        if freeze_backbone:
            router.backbone.eval()

        optimizer.zero_grad(set_to_none=True)

        # Shared forward pass on query/model batch for ranking & cost/latency
        b_idx = rng.integers(0, n_rows, size=bs)
        yb = y_t[b_idx].to(torch_device)
        cb = c_t[b_idx].to(torch_device)
        lb = l_t[b_idx].to(torch_device)
        gb = g_t[b_idx].to(torch_device)

        if freeze_backbone:
            assert cached_sx is not None and cached_em is not None
            pred_cost_usd, pred_latency_ms = router.cost_latency_head(cached_sx[b_idx], cached_em[b_idx])
            out = None
        else:
            qb = q_t[b_idx].to(torch_device)
            mb = m_t[b_idx].to(torch_device)
            metab = meta_t[b_idx].to(torch_device) if meta_t is not None else None
            out = router.forward_quality_members(qb, mb, query_meta=metab)
            pred_cost_usd = out["pred_cost_usd"]
            pred_latency_ms = out["pred_latency_ms"]

        # Cost/latency auxiliary prediction loss (relative log-scale MSE for stability)
        cost_loss = torch.nn.functional.mse_loss(
            torch.log1p(pred_cost_usd * 1e3), torch.log1p(cb * 1e3)
        )
        lat_loss = torch.nn.functional.mse_loss(
            torch.log1p(pred_latency_ms / 100.0), torch.log1p(lb / 100.0)
        )
        cl_loss = cost_loss + lat_loss

        # Per-head bootstrap quality + heteroscedastic + pairwise ranking loss
        q_loss_total = yb.new_tensor(0.0)
        for h_idx, qh in enumerate(router.quality_heads):
            if freeze_backbone:
                assert cached_sx is not None and cached_em is not None
                hb_idx = (
                    rng.choice(head_indices[h_idx], size=bs, replace=True)
                    if (bootstrap_heads and num_heads > 1 and n_rows > 10)
                    else b_idx
                )
                hy = y_t[hb_idx].to(torch_device)
                hg = g_t[hb_idx].to(torch_device)
                sy_mem = cached_sy_members[h_idx % len(cached_sy_members)]
                logit, q_var = qh(cached_sx[hb_idx], sy_mem[hb_idx], cached_em[hb_idx])
            elif bootstrap_heads and num_heads > 1 and n_rows > 10:
                hb_idx = rng.choice(head_indices[h_idx], size=bs, replace=True)
                hq = q_t[hb_idx].to(torch_device)
                hm = m_t[hb_idx].to(torch_device)
                hy = y_t[hb_idx].to(torch_device)
                hg = g_t[hb_idx].to(torch_device)
                hmeta = meta_t[hb_idx].to(torch_device) if meta_t is not None else None
                hsx = router.backbone.encode_context(hq, query_meta=hmeta)
                hem = router.backbone.model_encoder(hm)
                hlat = router.backbone.predictor(hsx, hem)
                logit, q_var = qh(hsx, hlat.mean, hem)
            else:
                assert out is not None
                logit = out["logits_members"][h_idx]
                q_var = out["quality_alea_var"] if h_idx == 0 else qh(out["sx"], out["sy_hat"], out["em"])[1]
                hy, hg = yb, gb

            probs = torch.sigmoid(logit)
            base_q = supervised_quality_loss(logit, hy, loss_type=quality_loss_type, from_logits=True)
            het_q = _heteroscedastic_quality_nll(probs.detach(), q_var, hy) if heteroscedastic_weight > 0 else 0.0
            rank_q = (
                pairwise_ranking_loss(probs, hy, hg, margin=ranking_margin)
                if ranking_weight > 0
                else 0.0
            )
            q_loss_total = q_loss_total + (base_q + heteroscedastic_weight * het_q + ranking_weight * rank_q)

        q_loss_total = q_loss_total / max(1, num_heads)
        total = q_loss_total + 0.1 * cl_loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        optimizer.step()

        history["quality_loss"].append(float(q_loss_total.detach()))
        history["cost_lat_loss"].append(float(cl_loss.detach()))
        if tracker is not None and (step + 1) % 50 == 0:
            tracker.log_metrics(
                "stage2",
                step + 1,
                {"quality_loss": history["quality_loss"][-1], "cost_lat_loss": history["cost_lat_loss"][-1]},
            )

    return history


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
