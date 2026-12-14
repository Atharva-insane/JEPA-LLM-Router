"""Modular JEPA prediction losses, VICReg/SIGReg regularizers, and quality/ranking losses."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from jepa_router.models.probabilistic import ProbabilisticPrediction


def gaussian_nll(
    target: torch.Tensor,
    pred: "ProbabilisticPrediction",
) -> torch.Tensor:
    """Exact NLL for diagonal or low-rank-plus-diagonal Gaussian latent prediction."""
    assert pred.log_var is not None
    diag_var = torch.exp(pred.log_var)
    inv_diag = 1.0 / (diag_var + 1e-6)
    diff = target - pred.mean
    d_dim = target.shape[-1]

    if pred.low_rank_factor is None:
        quad = (diff * diff * inv_diag).sum(dim=-1)
        log_det = pred.log_var.sum(dim=-1)
    else:
        u_mat = pred.low_rank_factor
        r_dim = u_mat.shape[-1]
        scaled_u = u_mat * inv_diag.unsqueeze(-1)
        eye_r = torch.eye(r_dim, device=target.device, dtype=target.dtype).unsqueeze(0)
        capacitance = eye_r + torch.bmm(u_mat.transpose(1, 2), scaled_u)
        _, logdet_cap = torch.linalg.slogdet(capacitance)
        log_det = pred.log_var.sum(dim=-1) + logdet_cap

        u_t_dinv_delta = torch.bmm(scaled_u.transpose(1, 2), diff.unsqueeze(-1))
        sol = torch.linalg.solve(capacitance, u_t_dinv_delta)
        quad = (diff * diff * inv_diag).sum(dim=-1) - (u_t_dinv_delta * sol).sum(dim=(1, 2))

    nll = 0.5 * (d_dim * math.log(2.0 * math.pi) + log_det + quad)
    return (nll / d_dim).mean()


def mixture_nll(
    target: torch.Tensor,
    pred: "ProbabilisticPrediction",
) -> torch.Tensor:
    """Exact log-sum-exp NLL for K-component diagonal Gaussian mixture latent prediction."""
    assert pred.mixture_logits is not None
    assert pred.mixture_means is not None
    assert pred.mixture_log_vars is not None

    log_pi = F.log_softmax(pred.mixture_logits, dim=-1)
    diff = target.unsqueeze(1) - pred.mixture_means
    inv_var = torch.exp(-pred.mixture_log_vars)
    d_dim = target.shape[-1]
    log_comp = -0.5 * (
        d_dim * math.log(2.0 * math.pi)
        + pred.mixture_log_vars.sum(dim=-1)
        + (diff * diff * inv_var).sum(dim=-1)
    )
    log_prob = torch.logsumexp(log_pi + log_comp, dim=-1)
    return (-log_prob / d_dim).mean()


def latent_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error in latent representation space."""
    return F.mse_loss(pred, target.detach())


def cosine_prediction_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """1 - cosine similarity between predicted and stop-gradient target latents."""
    sim = F.cosine_similarity(pred, target.detach(), dim=-1, eps=eps)
    return (1.0 - sim).mean()


def vicreg_loss(
    z: torch.Tensor,
    *,
    gamma: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg variance + covariance anti-collapse regularizer (Bardes et al., 2022)."""
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()

    cov = (zc.T @ zc) / max(1, z.shape[0] - 1)
    d = z.shape[1]
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / max(1, d)
    return var_weight * var_loss + cov_weight * cov_loss


def sigreg_loss(
    z: torch.Tensor,
    *,
    num_slices: int = 64,
    t_max: float = 5.0,
    num_knots: int = 17,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (SIGReg / Epps-Pulley characteristic test).

    Projects latents onto `num_slices` random unit directions and penalizes the weighted
    L2 distance between the empirical characteristic function and N(0, 1)'s exp(-t^2 / 2).
    """
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    bsz, dim = z.shape
    dirs = torch.randn(dim, num_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
    proj = z @ dirs  # (B, K)

    # Symmetric positive quadrature knots on (0, t_max] with Gaussian-decay weights
    t_grid = torch.linspace(0.2, t_max, num_knots, device=z.device, dtype=z.dtype)
    weights = torch.exp(-0.5 * t_grid ** 2)
    weights = weights / weights.sum()

    # Empirical characteristic function: E[cos(t * proj)] + i E[sin(t * proj)]
    angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (B, K, J)
    cos_mean = torch.cos(angles).mean(dim=0)              # (K, J)
    sin_mean = torch.sin(angles).mean(dim=0)              # (K, J)
    target_cf = torch.exp(-0.5 * t_grid ** 2).view(1, -1)

    sq_err = (cos_mean - target_cf) ** 2 + sin_mean ** 2  # (K, J)
    return (sq_err * weights.view(1, -1)).sum(dim=-1).mean() * float(bsz) ** 0.0


def supervised_quality_loss(
    logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_type: Literal["bce", "mse", "huber"] = "bce",
    from_logits: bool = True,
) -> torch.Tensor:
    """Supervised quality regression loss."""
    if loss_type == "bce":
        if from_logits:
            return F.binary_cross_entropy_with_logits(logits_or_probs, targets)
        return F.binary_cross_entropy(logits_or_probs.clamp(1e-6, 1.0 - 1e-6), targets)
    preds = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs
    if loss_type == "mse":
        return F.mse_loss(preds, targets)
    if loss_type == "huber":
        return F.huber_loss(preds, targets, delta=0.1)
    raise ValueError(f"Unknown quality loss_type {loss_type!r}.")


def pairwise_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    query_group_ids: torch.Tensor,
    *,
    margin: float = 0.05,
    temperature: float = 0.25,
) -> torch.Tensor:
    """Pairwise logistic ranking loss comparing candidate models within the same query."""
    # Pairwise comparisons inside batch where query_group_ids match and target diff > margin
    same_q = query_group_ids.unsqueeze(1) == query_group_ids.unsqueeze(0)
    diff_y = targets.unsqueeze(1) - targets.unsqueeze(0)
    valid = same_q & (diff_y > margin)
    if not valid.any():
        return scores.new_tensor(0.0)
    diff_pred = (scores.unsqueeze(1) - scores.unsqueeze(0)) / max(temperature, 1e-4)
    return F.softplus(-diff_pred[valid]).mean()


class JEPAPretrainObjective(nn.Module):
    """Composable Stage-1 JEPA training objective combining prediction and regularization."""

    def __init__(
        self,
        *,
        prediction_loss: Literal["mse", "cosine", "nll"] = "mse",
        regularizer: Literal["none", "vicreg", "sigreg", "both"] = "vicreg",
        reg_weight: float = 0.1,
        vicreg_var_weight: float = 1.0,
        vicreg_cov_weight: float = 0.04,
        sigreg_num_slices: int = 64,
    ) -> None:
        super().__init__()
        self.prediction_loss = prediction_loss
        self.regularizer = regularizer
        self.reg_weight = reg_weight
        self.vicreg_var_weight = vicreg_var_weight
        self.vicreg_cov_weight = vicreg_cov_weight
        self.sigreg_num_slices = sigreg_num_slices

    def _compute_reg(self, z: torch.Tensor) -> torch.Tensor:
        if self.regularizer == "none" or self.reg_weight == 0.0:
            return z.new_tensor(0.0)
        total = z.new_tensor(0.0)
        if self.regularizer in {"vicreg", "both"}:
            total = total + vicreg_loss(
                z,
                var_weight=self.vicreg_var_weight,
                cov_weight=self.vicreg_cov_weight,
            )
        if self.regularizer in {"sigreg", "both"}:
            total = total + sigreg_loss(z, num_slices=self.sigreg_num_slices)
        return total

    def forward(
        self,
        sx: torch.Tensor,
        pred: ProbabilisticPrediction,
        sy_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        sy = sy_target.detach()
        if self.prediction_loss == "mse":
            pred_l = latent_mse_loss(pred.mean, sy)
        elif self.prediction_loss == "cosine":
            pred_l = cosine_prediction_loss(pred.mean, sy)
        elif self.prediction_loss == "nll":
            if pred.mixture_logits is not None:
                pred_l = mixture_nll(sy, pred)
            elif pred.log_var is not None:
                pred_l = gaussian_nll(sy, pred)
            else:
                pred_l = latent_mse_loss(pred.mean, sy)
        else:
            raise ValueError(f"Unknown prediction_loss {self.prediction_loss!r}.")

        reg_sx = self._compute_reg(sx)
        reg_sy = self._compute_reg(pred.mean)
        reg_l = self.reg_weight * (reg_sx + reg_sy)
        total = pred_l + reg_l
        return total, {
            "total_loss": float(total.detach()),
            "pred_loss": float(pred_l.detach()),
            "reg_loss": float(reg_l.detach()),
        }
