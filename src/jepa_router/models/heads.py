"""Quality, ranking, and cost/latency heads trained on predicted JEPA latents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_router.models.jepa import JEPABackbone


class QualityHead(nn.Module):
    """Predicts quality logit and heteroscedastic log-variance from (s_x, s_y_hat, e_m)."""

    def __init__(
        self,
        latent_dim: int,
        model_emb_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        predict_variance: bool = True,
    ) -> None:
        super().__init__()
        in_dim = 2 * latent_dim + model_emb_dim
        self.predict_variance = predict_variance
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.mean_head = nn.Linear(hidden_dim // 2, 1)
        self.log_var_head = nn.Linear(hidden_dim // 2, 1) if predict_variance else None

    def forward(
        self,
        sx: torch.Tensor,
        sy_hat: torch.Tensor,
        em: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (quality_logit, quality_aleatoric_var) of shape (B,)."""
        h = self.trunk(torch.cat([sx, sy_hat, em], dim=-1))
        logit = self.mean_head(h).squeeze(-1)
        if self.log_var_head is not None:
            log_var = torch.clamp(self.log_var_head(h).squeeze(-1), -9.0, 1.0)
            var = torch.exp(log_var)
        else:
            var = torch.zeros_like(logit)
        return logit, var


class CostLatencyHead(nn.Module):
    """Predicts expected USD cost and latency (ms) before invocation from (s_x, e_m)."""

    def __init__(self, latent_dim: int, model_emb_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + model_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return positive predicted (cost_usd, latency_ms) via softplus."""
        raw = self.net(torch.cat([sx, em], dim=-1))
        cost_usd = F.softplus(raw[:, 0]) * 1e-2
        latency_ms = F.softplus(raw[:, 1]) * 500.0
        return cost_usd, latency_ms


@dataclass
class RouterPredictionBatch:
    """Full per-(query, model) model predictions prior to uncertainty calibration."""

    quality_mean: np.ndarray        # (N, M)
    quality_alea_var: np.ndarray    # (N, M)
    quality_epi_var: np.ndarray     # (N, M)
    latent_alea_var: np.ndarray     # (N, M)
    latent_epi_var: np.ndarray      # (N, M)
    pred_cost_usd: np.ndarray       # (N, M)
    pred_latency_ms: np.ndarray     # (N, M)
    sx: np.ndarray                  # (N, D)
    sy_hat: np.ndarray              # (N, M, D)


class JEPARouterModel(nn.Module):
    """Complete JEPA Router with ensemble quality heads and auxiliary cost/latency heads."""

    def __init__(
        self,
        backbone: JEPABackbone,
        *,
        head_hidden_dim: int = 128,
        num_quality_heads: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_quality_heads = num_quality_heads
        self.quality_heads = nn.ModuleList(
            [
                QualityHead(
                    latent_dim=backbone.latent_dim,
                    model_emb_dim=backbone.model_emb_dim,
                    hidden_dim=head_hidden_dim,
                    dropout=dropout,
                    predict_variance=True,
                )
                for _ in range(num_quality_heads)
            ]
        )
        self.cost_latency_head = CostLatencyHead(
            latent_dim=backbone.latent_dim,
            model_emb_dim=backbone.model_emb_dim,
        )

    def _predict_from_context(
        self,
        sx: torch.Tensor,
        model_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict quality across all ensemble members given pre-encoded context sx."""
        em = self.backbone.encode_model(model_idx)

        if hasattr(self.backbone.predictor, "forward_members"):
            lat_members = self.backbone.predictor.forward_members(sx, em)
            means_stack = torch.stack([o.mean for o in lat_members], dim=0)
            alea_stack = torch.stack([o.aleatoric_var for o in lat_members], dim=0)
            sy_mean = means_stack.mean(dim=0)
            lat_alea_vec = alea_stack.mean(dim=0)
            lat_epi_vec = (
                means_stack.var(dim=0, unbiased=False)
                if len(lat_members) > 1
                else torch.zeros_like(sy_mean)
            )
        else:
            pred_lat = self.backbone.predict(sx, em)
            lat_members = [pred_lat]
            sy_mean = pred_lat.mean
            lat_alea_vec = pred_lat.aleatoric_var
            lat_epi_vec = (
                pred_lat.epistemic_var
                if pred_lat.epistemic_var is not None
                else torch.zeros_like(sy_mean)
            )

        probs_list: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        vars_list: list[torch.Tensor] = []
        for idx, qh in enumerate(self.quality_heads):
            lat_m = lat_members[idx % len(lat_members)]
            logit, q_var = qh(sx, lat_m.mean, em)
            logits_list.append(logit)
            probs_list.append(torch.sigmoid(logit))
            vars_list.append(q_var)

        probs = torch.stack(probs_list, dim=0)
        logits = torch.stack(logits_list, dim=0)
        q_vars = torch.stack(vars_list, dim=0)
        cost_usd, latency_ms = self.cost_latency_head(sx, em)

        return {
            "sx": sx,
            "em": em,
            "sy_hat": sy_mean,
            "logits_members": logits,
            "probs_members": probs,
            "quality_mean": probs.mean(dim=0),
            "quality_alea_var": q_vars.mean(dim=0),
            "quality_epi_var": (
                probs.var(dim=0, unbiased=False) if len(self.quality_heads) > 1 else torch.zeros_like(probs[0])
            ),
            "latent_alea_var": lat_alea_vec.mean(dim=-1),
            "latent_epi_var": lat_epi_vec.mean(dim=-1),
            "pred_cost_usd": cost_usd,
            "pred_latency_ms": latency_ms,
        }

    def forward_quality_members(
        self,
        query_emb: torch.Tensor,
        model_idx: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict quality across all ensemble members strictly from pre-invocation inputs."""
        sx = self.backbone.encode_context(query_emb, query_meta=query_meta)
        return self._predict_from_context(sx, model_idx)

    @torch.no_grad()
    def predict_all_models(
        self,
        query_emb: np.ndarray | torch.Tensor,
        *,
        query_meta: np.ndarray | torch.Tensor | None = None,
        model_indices: list[int] | None = None,
        device: str = "cpu",
    ) -> RouterPredictionBatch:
        """Predict quality, decomposed variances, cost, and latency across candidate models."""
        self.eval()
        torch_device = torch.device(device)
        q_t = torch.as_tensor(query_emb, dtype=torch.float32, device=torch_device)
        meta_t = (
            torch.as_tensor(query_meta, dtype=torch.float32, device=torch_device)
            if query_meta is not None
            else None
        )
        mids = model_indices if model_indices is not None else list(range(self.backbone.num_models))
        n_q = q_t.shape[0]
        n_m = len(mids)

        q_mean = np.zeros((n_q, n_m), dtype=np.float32)
        q_alea = np.zeros((n_q, n_m), dtype=np.float32)
        q_epi = np.zeros((n_q, n_m), dtype=np.float32)
        l_alea = np.zeros((n_q, n_m), dtype=np.float32)
        l_epi = np.zeros((n_q, n_m), dtype=np.float32)
        c_usd = np.zeros((n_q, n_m), dtype=np.float32)
        lat_ms = np.zeros((n_q, n_m), dtype=np.float32)
        sy_all = np.zeros((n_q, n_m, self.backbone.latent_dim), dtype=np.float32)

        # Encode context once per query batch rather than M times
        sx = self.backbone.encode_context(q_t, query_meta=meta_t)
        sx_arr = sx.cpu().numpy().astype(np.float32)
        for col, m_id in enumerate(mids):
            m_t = torch.full((n_q,), m_id, dtype=torch.long, device=torch_device)
            out = self._predict_from_context(sx, m_t)
            q_mean[:, col] = out["quality_mean"].cpu().numpy()
            q_alea[:, col] = out["quality_alea_var"].cpu().numpy()
            q_epi[:, col] = out["quality_epi_var"].cpu().numpy()
            l_alea[:, col] = out["latent_alea_var"].cpu().numpy()
            l_epi[:, col] = out["latent_epi_var"].cpu().numpy()
            c_usd[:, col] = out["pred_cost_usd"].cpu().numpy()
            lat_ms[:, col] = out["pred_latency_ms"].cpu().numpy()
            sy_all[:, col, :] = out["sy_hat"].cpu().numpy()

        return RouterPredictionBatch(
            quality_mean=q_mean,
            quality_alea_var=q_alea,
            quality_epi_var=q_epi,
            latent_alea_var=l_alea,
            latent_epi_var=l_epi,
            pred_cost_usd=c_usd,
            pred_latency_ms=lat_ms,
            sx=sx_arr,
            sy_hat=sy_all,
        )
