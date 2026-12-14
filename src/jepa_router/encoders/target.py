"""EMA target encoder with stop-gradient and configurable momentum schedule."""

from __future__ import annotations

import copy
import math
from typing import Literal

import torch
import torch.nn as nn

from jepa_router.encoders.context import ContextEncoder


class TargetEncoder(nn.Module):
    """Encodes post-invocation responses into target latents s_y using EMA-tracked trunk.

    When `response_dim == query_dim` and `target_mode == 'response_only'`, the target
    encoder can mirror the exact input projection and trunk of `ContextEncoder` via EMA.
    When `response_dim != query_dim` or `target_mode == 'query_plus_response'`, the shared
    trunk is updated by EMA from `ContextEncoder.trunk`, while response inputs enter via an
    orthogonal normalized projection so no target weights are ever updated by direct gradients.
    """

    def __init__(
        self,
        context_encoder: ContextEncoder,
        response_dim: int,
        *,
        target_mode: Literal["query_plus_response", "response_only"] = "query_plus_response",
    ) -> None:
        super().__init__()
        self.query_dim = context_encoder.query_dim
        self.meta_dim = context_encoder.meta_dim
        self.response_dim = response_dim
        self.hidden_dim = context_encoder.hidden_dim
        self.latent_dim = context_encoder.latent_dim
        self.target_mode = target_mode

        # Exact EMA copy of the context trunk
        self.trunk = copy.deepcopy(context_encoder.trunk)
        self.out_norm = nn.LayerNorm(self.latent_dim)

        # Response projection: orthogonal init preserves geometry without collapse
        self.resp_proj = nn.Linear(response_dim, self.hidden_dim, bias=False)
        nn.init.orthogonal_(self.resp_proj.weight)
        self.resp_norm = nn.LayerNorm(self.hidden_dim)

        if target_mode == "query_plus_response":
            self.query_proj = copy.deepcopy(context_encoder.query_proj)
            self._share_query_proj_ema = True
        elif response_dim == self.query_dim and context_encoder.meta_dim == 0:
            self.query_proj = None
            self._share_query_proj_ema = False
            # Mirror context input projection when response lives in same semantic space
            self.resp_proj = copy.deepcopy(context_encoder.query_proj[0])
            self._mirror_same_space = True
        else:
            self.query_proj = None
            self._share_query_proj_ema = False
            self._mirror_same_space = False

        if not hasattr(self, "_mirror_same_space"):
            self._mirror_same_space = False

        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        response_emb: torch.Tensor,
        query_emb: torch.Tensor | None = None,
        query_meta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if response_emb.shape[-1] != self.response_dim:
            raise ValueError(f"Expected response_dim={self.response_dim}, got {response_emb.shape[-1]}")

        if self._mirror_same_space:
            h = torch.nn.functional.gelu(self.resp_norm(self.resp_proj(response_emb)))
        else:
            hr = torch.nn.functional.gelu(self.resp_norm(self.resp_proj(response_emb)))
            if self.target_mode == "query_plus_response":
                if query_emb is None:
                    raise ValueError("query_emb is required when target_mode='query_plus_response'.")
                if self.meta_dim > 0:
                    if query_meta is None:
                        query_meta = torch.zeros(
                            query_emb.shape[0],
                            self.meta_dim,
                            device=query_emb.device,
                            dtype=query_emb.dtype,
                        )
                    xq = torch.cat([query_emb, query_meta], dim=-1)
                else:
                    xq = query_emb
                hq = self.query_proj(xq)
                h = 0.5 * hq + 0.5 * hr
            else:
                h = hr
        return self.out_norm(self.trunk(h)).detach()

    @torch.no_grad()
    def ema_update(self, context_encoder: ContextEncoder, tau: float) -> None:
        """Update EMA-tracked target weights from the online context encoder."""
        if not (0.0 <= tau < 1.0):
            raise ValueError(f"EMA tau must be in [0, 1), got {tau}")
        for p_tgt, p_ctx in zip(self.trunk.parameters(), context_encoder.trunk.parameters()):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)
        if self._share_query_proj_ema and self.query_proj is not None:
            for p_tgt, p_ctx in zip(self.query_proj.parameters(), context_encoder.query_proj.parameters()):
                p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)
        if self._mirror_same_space:
            for p_tgt, p_ctx in zip(self.resp_proj.parameters(), context_encoder.query_proj[0].parameters()):
                p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)


def compute_ema_tau(
    step: int,
    total_steps: int,
    tau_start: float = 0.99,
    tau_end: float = 0.999,
    schedule: Literal["constant", "cosine"] = "cosine",
) -> float:
    """Compute EMA momentum coefficient at training step `step`."""
    if schedule == "constant" or total_steps <= 1:
        return float(tau_start)
    if schedule == "cosine":
        progress = min(max(step / max(1, total_steps - 1), 0.0), 1.0)
        return float(tau_end - (tau_end - tau_start) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown EMA schedule {schedule!r}.")
