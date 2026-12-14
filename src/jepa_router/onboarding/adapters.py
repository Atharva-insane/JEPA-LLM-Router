"""Unseen-LLM onboarding: zero-shot metadata, unsupervised (q, r), and few-shot adapters."""

from __future__ import annotations

import copy
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_router.data.schemas import ModelSpec, RoutingDataset
from jepa_router.data.splits import assert_no_leakage
from jepa_router.losses.jepa_losses import supervised_quality_loss
from jepa_router.models.heads import JEPARouterModel, RouterPredictionBatch


class LatentAdapter(nn.Module):
    """Lightweight parameter-efficient adapter operating on predicted latent s_y_hat."""

    def __init__(
        self,
        latent_dim: int,
        adapter_type: Literal["embedding", "embedding_proj", "film", "lora"],
        lora_rank: int = 4,
    ) -> None:
        super().__init__()
        self.adapter_type = adapter_type
        self.latent_dim = latent_dim

        if adapter_type == "embedding":
            pass
        elif adapter_type == "embedding_proj":
            self.proj = nn.Linear(latent_dim, latent_dim)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif adapter_type == "film":
            self.gamma = nn.Parameter(torch.zeros(latent_dim))
            self.beta = nn.Parameter(torch.zeros(latent_dim))
        elif adapter_type == "lora":
            self.lora_a = nn.Parameter(torch.randn(latent_dim, lora_rank) * 0.05)
            self.lora_b = nn.Parameter(torch.zeros(lora_rank, latent_dim))
        else:
            raise ValueError(f"Unsupported latent adapter_type {adapter_type!r}.")

    def forward(self, sy_hat: torch.Tensor) -> torch.Tensor:
        if self.adapter_type == "embedding":
            return sy_hat
        if self.adapter_type == "embedding_proj":
            return sy_hat + self.proj(sy_hat)
        if self.adapter_type == "film":
            return (1.0 + self.gamma) * sy_hat + self.beta
        # lora
        return sy_hat + (sy_hat @ self.lora_a) @ self.lora_b


class SupervisedNewModelHead(nn.Module):
    """Supervised adaptation baseline: frozen context s_x -> fresh MLP quality head."""

    def __init__(self, latent_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sx: torch.Tensor) -> torch.Tensor:
        return self.net(sx).squeeze(-1)


class OnboardedRouter(nn.Module):
    """Wraps a frozen JEPARouterModel for seen models plus an adapted branch for a new LLM."""

    def __init__(
        self,
        base_router: JEPARouterModel,
        new_spec: ModelSpec,
        *,
        adapter_type: Literal["embedding", "embedding_proj", "film", "lora", "supervised"],
        initial_emb: torch.Tensor,
        lora_rank: int = 4,
    ) -> None:
        super().__init__()
        # Keep base router strictly frozen so seen models are unaffected
        self.base_router = base_router
        for p in self.base_router.parameters():
            p.requires_grad_(False)
        self.base_router.eval()

        self.new_spec = new_spec
        self.adapter_type = adapter_type
        self.new_emb = nn.Parameter(initial_emb.clone().detach())
        self.register_buffer("init_emb_anchor", initial_emb.clone().detach())

        if adapter_type == "supervised":
            self.latent_adapter = None
            self.sup_head = SupervisedNewModelHead(base_router.backbone.latent_dim)
        else:
            self.latent_adapter = LatentAdapter(
                base_router.backbone.latent_dim,
                adapter_type=adapter_type,
                lora_rank=lora_rank,
            )
            self.sup_head = None

    def _predict_new_latent_and_quality(
        self,
        query_emb: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        backbone = self.base_router.backbone
        sx = backbone.encode_context(query_emb, query_meta=query_meta)
        em = self.new_emb.expand(sx.shape[0], -1)

        if hasattr(backbone.predictor, "forward_members"):
            lat_members = backbone.predictor.forward_members(sx, em)
            pred_lat = backbone.predictor(sx, em)
        else:
            pred_lat = backbone.predictor(sx, em)
            lat_members = [pred_lat]

        if self.adapter_type == "supervised":
            assert self.sup_head is not None
            logit = self.sup_head(sx)
            prob = torch.sigmoid(logit)
            c_usd, lat_ms = self.base_router.cost_latency_head(sx, em)
            return {
                "sx": sx,
                "sy_hat": pred_lat.mean,
                "logit_mean": logit,
                "quality_mean": prob,
                "quality_alea_var": torch.zeros_like(prob),
                "quality_epi_var": torch.zeros_like(prob),
                "latent_alea_var": pred_lat.aleatoric_var.mean(dim=-1),
                "latent_epi_var": torch.zeros_like(prob),
                "pred_cost_usd": c_usd,
                "pred_latency_ms": lat_ms,
            }

        assert self.latent_adapter is not None
        sy_adapted = self.latent_adapter(pred_lat.mean)
        logits_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        vars_list: list[torch.Tensor] = []
        for idx, qh in enumerate(self.base_router.quality_heads):
            lat_m = lat_members[idx % len(lat_members)]
            sy_m = self.latent_adapter(lat_m.mean)
            logit, q_var = qh(sx, sy_m, em)
            logits_list.append(logit)
            probs_list.append(torch.sigmoid(logit))
            vars_list.append(q_var)

        probs = torch.stack(probs_list, dim=0)
        logits = torch.stack(logits_list, dim=0)
        q_vars = torch.stack(vars_list, dim=0)
        c_usd, lat_ms = self.base_router.cost_latency_head(sx, em)

        return {
            "sx": sx,
            "sy_hat": sy_adapted,
            "logit_mean": logits.mean(dim=0),
            "quality_mean": probs.mean(dim=0),
            "quality_alea_var": q_vars.mean(dim=0),
            "quality_epi_var": probs.var(dim=0, unbiased=False) if len(probs_list) > 1 else torch.zeros_like(probs[0]),
            "latent_alea_var": pred_lat.aleatoric_var.mean(dim=-1),
            "latent_epi_var": (
                pred_lat.epistemic_var.mean(dim=-1)
                if pred_lat.epistemic_var is not None
                else torch.zeros_like(probs[0])
            ),
            "pred_cost_usd": c_usd,
            "pred_latency_ms": lat_ms,
        }

    @torch.no_grad()
    def predict_all_models(
        self,
        query_emb: np.ndarray | torch.Tensor,
        *,
        query_meta: np.ndarray | torch.Tensor | None = None,
        seen_model_indices: list[int] | None = None,
        device: str = "cpu",
    ) -> RouterPredictionBatch:
        """Predict across all seen models plus the newly onboarded model (last column)."""
        self.eval()
        base_pred = self.base_router.predict_all_models(
            query_emb,
            query_meta=query_meta,
            model_indices=seen_model_indices,
            device=device,
        )
        torch_device = torch.device(device)
        q_t = torch.as_tensor(query_emb, dtype=torch.float32, device=torch_device)
        meta_t = (
            torch.as_tensor(query_meta, dtype=torch.float32, device=torch_device)
            if query_meta is not None
            else None
        )
        new_out = self._predict_new_latent_and_quality(q_t, query_meta=meta_t)

        def _cat_col(base_arr: np.ndarray, new_t: torch.Tensor) -> np.ndarray:
            return np.concatenate([base_arr, new_t.cpu().numpy()[:, None]], axis=1).astype(np.float32)

        return RouterPredictionBatch(
            quality_mean=_cat_col(base_pred.quality_mean, new_out["quality_mean"]),
            quality_alea_var=_cat_col(base_pred.quality_alea_var, new_out["quality_alea_var"]),
            quality_epi_var=_cat_col(base_pred.quality_epi_var, new_out["quality_epi_var"]),
            latent_alea_var=_cat_col(base_pred.latent_alea_var, new_out["latent_alea_var"]),
            latent_epi_var=_cat_col(base_pred.latent_epi_var, new_out["latent_epi_var"]),
            pred_cost_usd=_cat_col(base_pred.pred_cost_usd, new_out["pred_cost_usd"]),
            pred_latency_ms=_cat_col(base_pred.pred_latency_ms, new_out["pred_latency_ms"]),
            sx=base_pred.sx,
            sy_hat=np.concatenate(
                [base_pred.sy_hat, new_out["sy_hat"].cpu().numpy()[:, None, :]], axis=1
            ).astype(np.float32),
        )


def _compute_initial_embedding(
    base_router: JEPARouterModel,
    new_spec: ModelSpec,
    onboard_ds: RoutingDataset | None,
    device: torch.device,
) -> torch.Tensor:
    me = base_router.backbone.model_encoder
    with torch.no_grad():
        if me.repr_type == "id":
            return me.id_embedding.weight.mean(dim=0, keepdim=True).to(device)

        meta_vec = torch.from_numpy(new_spec.metadata_vector()).unsqueeze(0).to(device)
        if me.repr_type == "metadata":
            return me.forward_from_features(metadata=meta_vec)

        # Compute behavioural vector from unlabelled responses if available; else mean seen behaviour
        if onboard_ds is not None and len(onboard_ds) > 0 and all(
            r.response_embedding is not None for r in onboard_ds.records
        ):
            r_mat = torch.from_numpy(
                np.stack([r.response_embedding for r in onboard_ds.records], axis=0).astype(np.float32)
            ).to(device)
            mean_r = r_mat.mean(dim=0)
            std_r = r_mat.std(dim=0, unbiased=False) if len(r_mat) > 1 else torch.zeros_like(mean_r)
            beh_vec = torch.cat([mean_r, std_r], dim=-1).unsqueeze(0)
        else:
            beh_vec = me.model_behaviour.mean(dim=0, keepdim=True).to(device)

        if me.repr_type == "behavioural":
            return me.forward_from_features(behavioural=beh_vec)

        # Hybrid: use mean seen id embedding + metadata + behavioural
        id_mean = me.id_embedding.weight.mean(dim=0, keepdim=True).to(device)
        assert me.meta_net is not None and me.beh_net is not None and me.fusion is not None
        return me.fusion(torch.cat([id_mean, me.meta_net(meta_vec), me.beh_net(beh_vec)], dim=-1))


def onboard_new_model(
    base_router: JEPARouterModel,
    new_spec: ModelSpec,
    *,
    mode: Literal["zero_shot", "unsupervised", "few_shot"] = "few_shot",
    adapter_type: Literal["embedding", "embedding_proj", "film", "lora", "supervised"] = "embedding",
    onboard_train_ds: RoutingDataset | None = None,
    onboard_test_ds: RoutingDataset | None = None,
    lora_rank: int = 4,
    steps: int = 250,
    lr: float = 2e-2,
    anchor_weight: float = 1e-2,
    latent_align_weight: float = 0.5,
    device: str = "cpu",
    seed: int = 0,
) -> OnboardedRouter:
    """Onboard an unseen LLM using zero-shot metadata, unlabelled (q, r), or few-shot labels."""
    if onboard_train_ds is not None and onboard_test_ds is not None:
        assert_no_leakage({"onboard_train": onboard_train_ds, "onboard_test": onboard_test_ds})

    if mode != "zero_shot":
        if onboard_train_ds is None or len(onboard_train_ds) == 0:
            raise ValueError(f"mode={mode!r} requires a non-empty onboard_train_ds.")
        # Filter strictly to the target unseen model
        onboard_train_ds = onboard_train_ds.filter_models([new_spec.model_id])
        if len(onboard_train_ds) == 0:
            raise ValueError(f"No records found for unseen model {new_spec.model_id!r}.")

    torch_device = torch.device(device)
    # Shallow copy wrapper shares frozen base_router safely without mutating its parameters
    frozen_base = copy.deepcopy(base_router).to(torch_device)
    init_emb = _compute_initial_embedding(frozen_base, new_spec, onboard_train_ds, torch_device)
    adapted = OnboardedRouter(
        frozen_base,
        new_spec,
        adapter_type=adapter_type,
        initial_emb=init_emb,
        lora_rank=lora_rank,
    ).to(torch_device)

    if mode == "zero_shot":
        if adapter_type != "embedding":
            raise ValueError("zero_shot mode only supports adapter_type='embedding'.")
        return adapted

    assert onboard_train_ds is not None
    arr = onboard_train_ds.to_long_arrays([new_spec.model_id])
    q_t = torch.from_numpy(arr["query_emb"]).float().to(torch_device)
    has_resp = "response_emb" in arr
    r_t = torch.from_numpy(arr["response_emb"]).float().to(torch_device) if has_resp else None
    meta_t = (
        torch.from_numpy(
            np.stack([r.metadata["pre_invocation_features"] for r in onboard_train_ds.records], axis=0).astype(
                np.float32
            )
        ).to(torch_device)
        if frozen_base.backbone.context_encoder.meta_dim > 0
        and "pre_invocation_features" in onboard_train_ds.records[0].metadata
        else None
    )

    if mode == "unsupervised":
        if adapter_type == "supervised":
            raise ValueError("adapter_type='supervised' requires labelled data; cannot run unsupervised.")
        if r_t is None:
            raise ValueError("unsupervised mode requires response embeddings.")
        with torch.no_grad():
            sy_tgt = frozen_base.backbone.target_encoder(r_t, query_emb=q_t, query_meta=meta_t)
    else:  # few_shot
        if not arr["has_quality"].all():
            labelled = onboard_train_ds.filter_labelled()
            if len(labelled) == 0:
                raise ValueError("few_shot mode requires at least one labelled record.")
            arr = labelled.to_long_arrays([new_spec.model_id])
            q_t = torch.from_numpy(arr["query_emb"]).float().to(torch_device)
            r_t = (
                torch.from_numpy(arr["response_emb"]).float().to(torch_device)
                if "response_emb" in arr
                else None
            )
            meta_t = (
                torch.from_numpy(
                    np.stack([r.metadata["pre_invocation_features"] for r in labelled.records], axis=0).astype(
                        np.float32
                    )
                ).to(torch_device)
                if frozen_base.backbone.context_encoder.meta_dim > 0
                and "pre_invocation_features" in labelled.records[0].metadata
                else None
            )
        y_t = torch.from_numpy(arr["quality"]).float().to(torch_device)
        sy_tgt = None
        if r_t is not None and adapter_type != "supervised":
            with torch.no_grad():
                sy_tgt = frozen_base.backbone.target_encoder(r_t, query_emb=q_t, query_meta=meta_t)

    train_params = [p for p in adapted.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n_k = len(q_t)

    for _ in range(steps):
        adapted.train()
        frozen_base.eval()
        idx = np.arange(n_k) if n_k <= 64 else rng.integers(0, n_k, size=64)
        qb = q_t[idx]
        metab = meta_t[idx] if meta_t is not None else None

        optimizer.zero_grad(set_to_none=True)
        out = adapted._predict_new_latent_and_quality(qb, query_meta=metab)

        loss = anchor_weight * F.mse_loss(adapted.new_emb, adapted.init_emb_anchor)
        if mode == "unsupervised":
            assert sy_tgt is not None
            loss = loss + F.mse_loss(out["sy_hat"], sy_tgt[idx])
        else:
            yb = y_t[idx]
            loss = loss + supervised_quality_loss(out["logit_mean"], yb, loss_type="bce", from_logits=True)
            if sy_tgt is not None and adapter_type != "supervised":
                loss = loss + latent_align_weight * F.mse_loss(out["sy_hat"], sy_tgt[idx])

        loss.backward()
        optimizer.step()

    return adapted
