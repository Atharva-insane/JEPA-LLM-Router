"""Probabilistic latent predictors: Gaussian (diag / low-rank+diag), Mixture Density, Ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_router.models.predictors import build_predictor


@dataclass
class ProbabilisticPrediction:
    """Unified output container for deterministic, Gaussian, mixture, and ensemble predictors."""

    mean: torch.Tensor                          # (B, D) expected target latent
    aleatoric_var: torch.Tensor                 # (B, D) predicted per-dim variance
    epistemic_var: torch.Tensor | None = None   # (B, D) ensemble disagreement variance
    log_var: torch.Tensor | None = None         # (B, D)
    low_rank_factor: torch.Tensor | None = None # (B, D, R)
    mixture_logits: torch.Tensor | None = None  # (B, K)
    mixture_means: torch.Tensor | None = None   # (B, K, D)
    mixture_log_vars: torch.Tensor | None = None  # (B, K, D)


class GaussianLatentPredictor(nn.Module):
    """Heteroscedastic Gaussian predictor with optional low-rank covariance factor."""

    def __init__(
        self,
        backbone_predictor: nn.Module,
        latent_dim: int,
        low_rank: int = 0,
        min_log_var: float = -6.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone_predictor
        self.latent_dim = latent_dim
        self.low_rank = low_rank
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

        self.mean_head = nn.Linear(latent_dim, latent_dim)
        self.log_var_head = nn.Linear(latent_dim, latent_dim)
        self.low_rank_head = (
            nn.Linear(latent_dim, latent_dim * low_rank) if low_rank > 0 else None
        )

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> ProbabilisticPrediction:
        h = self.backbone(sx, em)
        mu = h + self.mean_head(h)
        log_var = torch.clamp(self.log_var_head(h), self.min_log_var, self.max_log_var)
        diag_var = torch.exp(log_var)
        u_mat = None
        total_var = diag_var
        if self.low_rank_head is not None and self.low_rank > 0:
            u_mat = self.low_rank_head(h).view(-1, self.latent_dim, self.low_rank) * 0.25
            total_var = diag_var + (u_mat ** 2).sum(dim=-1)
        return ProbabilisticPrediction(
            mean=mu,
            aleatoric_var=total_var,
            log_var=log_var,
            low_rank_factor=u_mat,
        )


class MixtureLatentPredictor(nn.Module):
    """K-component Gaussian Mixture predictor capturing multi-modal valid response distributions."""

    def __init__(
        self,
        backbone_predictor: nn.Module,
        latent_dim: int,
        num_components: int = 4,
        min_log_var: float = -6.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone_predictor
        self.latent_dim = latent_dim
        self.num_components = num_components
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

        self.pi_head = nn.Linear(latent_dim, num_components)
        self.means_head = nn.Linear(latent_dim, num_components * latent_dim)
        self.log_vars_head = nn.Linear(latent_dim, num_components * latent_dim)

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> ProbabilisticPrediction:
        h = self.backbone(sx, em)
        bsz = h.shape[0]
        logits = self.pi_head(h)
        probs = F.softmax(logits, dim=-1)  # (B, K)
        means = self.means_head(h).view(bsz, self.num_components, self.latent_dim)
        log_vars = torch.clamp(
            self.log_vars_head(h).view(bsz, self.num_components, self.latent_dim),
            self.min_log_var,
            self.max_log_var,
        )
        vars_k = torch.exp(log_vars)

        # Law of total variance: E[Var] + Var(E)
        exp_mean = (probs.unsqueeze(-1) * means).sum(dim=1)
        within_var = (probs.unsqueeze(-1) * vars_k).sum(dim=1)
        between_var = (probs.unsqueeze(-1) * (means - exp_mean.unsqueeze(1)) ** 2).sum(dim=1)
        return ProbabilisticPrediction(
            mean=exp_mean,
            aleatoric_var=within_var + between_var,
            mixture_logits=logits,
            mixture_means=means,
            mixture_log_vars=log_vars,
        )


class DeterministicPredictorWrapper(nn.Module):
    """Wraps a deterministic predictor into the unified ProbabilisticPrediction interface."""

    def __init__(self, backbone_predictor: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone_predictor

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> ProbabilisticPrediction:
        mu = self.backbone(sx, em)
        return ProbabilisticPrediction(
            mean=mu,
            aleatoric_var=torch.zeros_like(mu),
        )


class EnsemblePredictor(nn.Module):
    """Deep ensemble of conditional predictors decomposing aleatoric and epistemic variance."""

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        if not members:
            raise ValueError("EnsemblePredictor requires at least 1 member.")
        self.members = nn.ModuleList(members)

    def forward_members(self, sx: torch.Tensor, em: torch.Tensor) -> list[ProbabilisticPrediction]:
        return [m(sx, em) for m in self.members]

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> ProbabilisticPrediction:
        outs = self.forward_members(sx, em)
        means = torch.stack([o.mean for o in outs], dim=0)            # (E, B, D)
        alea = torch.stack([o.aleatoric_var for o in outs], dim=0)    # (E, B, D)
        mean_avg = means.mean(dim=0)
        epistemic_var = means.var(dim=0, unbiased=False) if len(outs) > 1 else torch.zeros_like(mean_avg)
        return ProbabilisticPrediction(
            mean=mean_avg,
            aleatoric_var=alea.mean(dim=0),
            epistemic_var=epistemic_var,
        )


def build_probabilistic_predictor(
    *,
    predictor_type: Literal["concat_mlp", "film", "transformer"],
    probabilistic_mode: Literal["deterministic", "gaussian", "mixture", "ensemble"],
    latent_dim: int,
    model_emb_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    transformer_heads: int = 4,
    transformer_layers: int = 2,
    num_mixture_components: int = 4,
    ensemble_size: int = 5,
    gaussian_low_rank: int = 4,
) -> nn.Module:
    """Construct a predictor matching the requested deterministic or probabilistic mode."""

    def _make_single(mode: str) -> nn.Module:
        core = build_predictor(
            predictor_type=predictor_type,
            latent_dim=latent_dim,
            model_emb_dim=model_emb_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
        )
        if mode == "deterministic":
            return DeterministicPredictorWrapper(core)
        if mode == "gaussian":
            return GaussianLatentPredictor(core, latent_dim=latent_dim, low_rank=gaussian_low_rank)
        if mode == "mixture":
            return MixtureLatentPredictor(
                core, latent_dim=latent_dim, num_components=num_mixture_components
            )
        raise ValueError(f"Unsupported single predictor mode {mode!r}.")

    if probabilistic_mode == "ensemble":
        members = [_make_single("gaussian") for _ in range(ensemble_size)]
        return EnsemblePredictor(members)
    return _make_single(probabilistic_mode)
