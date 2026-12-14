"""Pre-invocation context encoder (never receives response features)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block with GELU activation."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class ContextEncoder(nn.Module):
    """Encodes pre-invocation query embeddings (and optional query metadata) into s_x."""

    def __init__(
        self,
        query_dim: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        meta_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.query_dim = query_dim
        self.meta_dim = meta_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.query_proj = nn.Sequential(
            nn.Linear(query_dim + meta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.trunk = nn.Sequential(
            ResidualBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, query_emb: torch.Tensor, query_meta: torch.Tensor | None = None) -> torch.Tensor:
        if query_emb.shape[-1] != self.query_dim:
            raise ValueError(f"Expected query_dim={self.query_dim}, got {query_emb.shape[-1]}")
        if self.meta_dim > 0:
            if query_meta is None:
                query_meta = torch.zeros(
                    query_emb.shape[0], self.meta_dim, device=query_emb.device, dtype=query_emb.dtype
                )
            x = torch.cat([query_emb, query_meta], dim=-1)
        else:
            x = query_emb
        h = self.query_proj(x)
        return self.trunk(h)
