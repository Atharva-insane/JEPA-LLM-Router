"""Supervised neural, frozen-architecture, and non-EMA latent regression baselines."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from jepa_router.baselines.classical import BaseRouterBaseline, _combine_features, _matrix_meta
from jepa_router.data.schemas import RoutingDataset
from jepa_router.encoders.context import ResidualBlock
from jepa_router.losses.jepa_losses import JEPAPretrainObjective
from jepa_router.models.heads import JEPARouterModel
from jepa_router.models.jepa import JEPABackbone
from jepa_router.models.trainer import (
    train_jepa_stage1,
    train_jepa_stage2,
    train_supervised_same_arch,
)


class SupervisedMLPRouter(BaseRouterBaseline):
    """End-to-end supervised PyTorch residual MLP predicting all M models from query."""

    name = "Supervised MLP"

    def __init__(
        self,
        hidden_dim: int = 128,
        steps: int = 500,
        lr: float = 2e-3,
        dropout: float = 0.1,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.lr = lr
        self.dropout = dropout
        self.seed = seed
        self.device = torch.device(device)
        self.net: nn.Module | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "SupervisedMLPRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        y = mat["quality"]
        mask = ~np.isnan(y)

        in_dim = feats.shape[-1]
        n_m = len(model_ids)
        torch.manual_seed(self.seed)
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            ResidualBlock(self.hidden_dim, dropout=self.dropout),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, n_m),
        ).to(self.device)

        x_t = torch.from_numpy(feats).float().to(self.device)
        y_t = torch.from_numpy(np.nan_to_num(y, nan=0.5)).float().to(self.device)
        m_t = torch.from_numpy(mask).bool().to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        rng = np.random.default_rng(self.seed)
        bs = min(128, len(x_t))

        self.net.train()
        for _ in range(self.steps):
            idx = rng.integers(0, len(x_t), size=bs)
            opt.zero_grad(set_to_none=True)
            logits = self.net(x_t[idx])
            mb = m_t[idx]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mb], y_t[idx][mb])
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        assert self.net is not None
        self.net.eval()
        feats = torch.from_numpy(_combine_features(query_emb, query_meta)).float().to(self.device)
        return torch.sigmoid(self.net(feats)).cpu().numpy().astype(np.float32)


class _TransformerQualityNet(nn.Module):
    def __init__(self, in_dim: int, n_models: int, d_model: int = 96, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.q_proj = nn.Linear(in_dim, d_model)
        self.model_tokens = nn.Parameter(torch.randn(1, n_models, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        q_tok = self.q_proj(x).unsqueeze(1)
        m_tok = self.model_tokens.expand(bsz, -1, -1)
        h = self.encoder(torch.cat([q_tok, m_tok], dim=1))
        return self.head(h[:, 1:, :]).squeeze(-1)


class SupervisedTransformerRouter(BaseRouterBaseline):
    """Supervised Transformer attending over query token and candidate model tokens."""

    name = "Supervised Transformer"

    def __init__(self, steps: int = 500, lr: float = 1.5e-3, seed: int = 0, device: str = "cpu") -> None:
        self.steps = steps
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        self.net: _TransformerQualityNet | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "SupervisedTransformerRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        y = mat["quality"]
        mask = ~np.isnan(y)

        torch.manual_seed(self.seed)
        self.net = _TransformerQualityNet(feats.shape[-1], len(model_ids)).to(self.device)
        x_t = torch.from_numpy(feats).float().to(self.device)
        y_t = torch.from_numpy(np.nan_to_num(y, nan=0.5)).float().to(self.device)
        m_t = torch.from_numpy(mask).bool().to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        rng = np.random.default_rng(self.seed)
        bs = min(128, len(x_t))

        self.net.train()
        for _ in range(self.steps):
            idx = rng.integers(0, len(x_t), size=bs)
            opt.zero_grad(set_to_none=True)
            logits = self.net(x_t[idx])
            mb = m_t[idx]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mb], y_t[idx][mb])
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        assert self.net is not None
        self.net.eval()
        feats = torch.from_numpy(_combine_features(query_emb, query_meta)).float().to(self.device)
        return torch.sigmoid(self.net(feats)).cpu().numpy().astype(np.float32)


class OrdinaryLatentRegressionRouter(BaseRouterBaseline):
    """Ablation: identical JEPA architecture predicting responses WITHOUT EMA target."""

    name = "Latent Regression (no EMA)"

    def __init__(
        self,
        *,
        pretrain_epochs: int = 10,
        stage2_steps: int = 350,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.pretrain_epochs = pretrain_epochs
        self.stage2_steps = stage2_steps
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.device = device
        self.router: JEPARouterModel | None = None

    def fit_two_stage(
        self,
        pretrain_ds: RoutingDataset,
        sup_ds: RoutingDataset,
        model_ids: list[str],
    ) -> "OrdinaryLatentRegressionRouter":
        q_dim = pretrain_ds.records[0].query_embedding.shape[0]
        r_dim = pretrain_ds.records[0].response_embedding.shape[0]
        meta_dim = 4 if "pre_invocation_features" in pretrain_ds.records[0].metadata else 0
        backbone = JEPABackbone(
            num_models=len(model_ids),
            query_dim=q_dim,
            response_dim=r_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            meta_dim=meta_dim,
            model_emb_dim=24,
            model_repr_type="hybrid",
            predictor_type="film",
        )
        obj = JEPAPretrainObjective(prediction_loss="mse", regularizer="vicreg", reg_weight=0.15)
        train_jepa_stage1(
            backbone,
            pretrain_ds,
            model_ids,
            obj,
            epochs=self.pretrain_epochs,
            batch_size=128,
            use_ema=False,
            device=self.device,
            seed=self.seed,
        )
        self.router = JEPARouterModel(backbone, head_hidden_dim=96, num_quality_heads=3)
        train_jepa_stage2(
            self.router,
            sup_ds,
            model_ids,
            steps=self.stage2_steps,
            batch_size=128,
            device=self.device,
            seed=self.seed,
        )
        return self

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "OrdinaryLatentRegressionRouter":
        return self.fit_two_stage(dataset, dataset, model_ids)

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        assert self.router is not None
        return self.router.predict_all_models(query_emb, query_meta=query_meta, device=self.device).quality_mean


class SupervisedSameArchRouter(BaseRouterBaseline):
    """Ablation: identical JEPA architecture trained end-to-end on quality labels only."""

    name = "Supervised (same arch)"

    def __init__(
        self,
        *,
        steps: int = 500,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.steps = steps
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.device = device
        self.router: JEPARouterModel | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "SupervisedSameArchRouter":
        labelled = dataset.filter_labelled()
        q_dim = labelled.records[0].query_embedding.shape[0]
        r_dim = (
            labelled.records[0].response_embedding.shape[0]
            if labelled.records[0].response_embedding is not None
            else q_dim
        )
        meta_dim = 4 if "pre_invocation_features" in labelled.records[0].metadata else 0
        backbone = JEPABackbone(
            num_models=len(model_ids),
            query_dim=q_dim,
            response_dim=r_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            meta_dim=meta_dim,
            model_emb_dim=24,
            model_repr_type="metadata",
            predictor_type="film",
        )
        self.router = JEPARouterModel(backbone, head_hidden_dim=96, num_quality_heads=1)
        train_supervised_same_arch(
            self.router,
            labelled,
            model_ids,
            steps=self.steps,
            batch_size=128,
            device=self.device,
            seed=self.seed,
        )
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        assert self.router is not None
        return self.router.predict_all_models(query_emb, query_meta=query_meta, device=self.device).quality_mean
