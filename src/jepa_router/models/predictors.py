"""Model-conditioned JEPA predictors: ConcatMLP, FiLM, and ConditionalTransformer."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from jepa_router.encoders.context import ResidualBlock


class ConcatMLPPredictor(nn.Module):
    """Baseline conditional predictor concatenating context latent s_x and model vector e_m."""

    def __init__(
        self,
        latent_dim: int,
        model_emb_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + model_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            ResidualBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([sx, em], dim=-1))


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioned on model representation e_m."""

    def __init__(self, hidden_dim: int, model_emb_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.film_gen = nn.Linear(model_emb_dim, 2 * hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film_gen(em).chunk(2, dim=-1)
        h_mod = (1.0 + gamma) * self.norm(h) + beta
        return h + self.mlp(h_mod)


class FiLMPredictor(nn.Module):
    """Conditioned predictor using FiLM modulation across residual blocks."""

    def __init__(
        self,
        latent_dim: int,
        model_emb_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [FiLMLayer(hidden_dim, model_emb_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(sx)
        for layer in self.layers:
            h = layer(h, em)
        return self.out_proj(h)


class ConditionalTransformerPredictor(nn.Module):
    """Conditional Transformer predictor attending over [query_token, model_token, predict_token]."""

    def __init__(
        self,
        latent_dim: int,
        model_emb_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.sx_tok = nn.Linear(latent_dim, hidden_dim)
        self.em_tok = nn.Linear(model_emb_dim, hidden_dim)
        self.pred_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, hidden_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, sx: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
        bsz = sx.shape[0]
        t_pred = self.pred_query.expand(bsz, 1, -1)
        t_sx = self.sx_tok(sx).unsqueeze(1)
        t_em = self.em_tok(em).unsqueeze(1)
        seq = torch.cat([t_pred, t_sx, t_em], dim=1) + self.pos_emb
        out = self.transformer(seq)
        return self.out_proj(out[:, 0])


def build_predictor(
    predictor_type: Literal["concat_mlp", "film", "transformer"],
    latent_dim: int,
    model_emb_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    transformer_heads: int = 4,
    transformer_layers: int = 2,
) -> nn.Module:
    """Factory for deterministic conditional latent predictors."""
    if predictor_type == "concat_mlp":
        return ConcatMLPPredictor(latent_dim, model_emb_dim, hidden_dim=hidden_dim, dropout=dropout)
    if predictor_type == "film":
        return FiLMPredictor(
            latent_dim,
            model_emb_dim,
            hidden_dim=hidden_dim,
            num_layers=max(1, transformer_layers),
            dropout=dropout,
        )
    if predictor_type == "transformer":
        return ConditionalTransformerPredictor(
            latent_dim,
            model_emb_dim,
            hidden_dim=hidden_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unknown predictor_type {predictor_type!r}.")
