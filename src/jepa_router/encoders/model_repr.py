"""Model representations: ID embeddings, metadata, behavioural profiles, and hybrid fusion."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


class ModelRepresentationEncoder(nn.Module):
    """Encodes candidate LLMs into conditioning vectors e_m."""

    def __init__(
        self,
        num_models: int,
        emb_dim: int = 32,
        *,
        repr_type: Literal["id", "metadata", "behavioural", "hybrid"] = "hybrid",
        metadata_dim: int = 8,
        behavioural_dim: int = 0,
    ) -> None:
        super().__init__()
        self.num_models = num_models
        self.emb_dim = emb_dim
        self.repr_type = repr_type
        self.metadata_dim = metadata_dim
        self.behavioural_dim = behavioural_dim

        self.id_embedding = nn.Embedding(max(1, num_models), emb_dim)
        nn.init.normal_(self.id_embedding.weight, mean=0.0, std=0.25)

        if repr_type in {"metadata", "hybrid"}:
            self.meta_net = nn.Sequential(
                nn.Linear(metadata_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
                nn.Linear(emb_dim, emb_dim),
            )
        else:
            self.meta_net = None

        if repr_type in {"behavioural", "hybrid"}:
            if behavioural_dim <= 0:
                raise ValueError("behavioural_dim must be > 0 for behavioural/hybrid representations.")
            self.beh_net = nn.Sequential(
                nn.Linear(behavioural_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
                nn.Linear(emb_dim, emb_dim),
            )
        else:
            self.beh_net = None

        if repr_type == "hybrid":
            self.fusion = nn.Sequential(
                nn.Linear(emb_dim * 3, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
                nn.Linear(emb_dim, emb_dim),
            )
        else:
            self.fusion = None

        # Static buffers populated per model registry for fast batch lookup
        self.register_buffer("model_metadata", torch.zeros(max(1, num_models), metadata_dim))
        self.register_buffer(
            "model_behaviour",
            torch.zeros(max(1, num_models), max(1, behavioural_dim)),
        )

    def set_model_profiles(
        self,
        metadata: torch.Tensor | None = None,
        behavioural: torch.Tensor | None = None,
    ) -> None:
        """Store static metadata and unlabelled-probe behavioural summaries for registered models."""
        if metadata is not None:
            if metadata.shape != (self.num_models, self.metadata_dim):
                raise ValueError(
                    f"Expected metadata shape {(self.num_models, self.metadata_dim)}, got {tuple(metadata.shape)}"
                )
            self.model_metadata.copy_(metadata.to(self.model_metadata.device, dtype=self.model_metadata.dtype))
        if behavioural is not None and self.behavioural_dim > 0:
            if behavioural.shape != (self.num_models, self.behavioural_dim):
                raise ValueError(
                    f"Expected behavioural shape {(self.num_models, self.behavioural_dim)}, "
                    f"got {tuple(behavioural.shape)}"
                )
            self.model_behaviour.copy_(behavioural.to(self.model_behaviour.device, dtype=self.model_behaviour.dtype))

    @staticmethod
    @torch.no_grad()
    def compute_behavioural_profile(
        response_embs: torch.Tensor,
        model_indices: torch.Tensor,
        num_models: int,
    ) -> torch.Tensor:
        """Compute unlabelled behavioural signatures (per-model mean + std of probe responses)."""
        d_r = response_embs.shape[-1]
        out = torch.zeros(num_models, 2 * d_r, device=response_embs.device, dtype=response_embs.dtype)
        for m in range(num_models):
            mask = model_indices == m
            if mask.any():
                sub = response_embs[mask]
                mean = sub.mean(dim=0)
                std = sub.std(dim=0, unbiased=False) if sub.shape[0] > 1 else torch.zeros_like(mean)
                out[m] = torch.cat([mean, std], dim=-1)
        return out

    def forward_from_features(
        self,
        model_idx: torch.Tensor | None = None,
        metadata: torch.Tensor | None = None,
        behavioural: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode model representations directly from provided features (supports unseen models)."""
        if self.repr_type == "id":
            if model_idx is None:
                raise ValueError("model_idx is required when repr_type='id'.")
            return self.id_embedding(model_idx)

        if self.repr_type == "metadata":
            assert self.meta_net is not None
            if metadata is None:
                assert model_idx is not None
                metadata = self.model_metadata[model_idx]
            return self.meta_net(metadata)

        if self.repr_type == "behavioural":
            assert self.beh_net is not None
            if behavioural is None:
                assert model_idx is not None
                behavioural = self.model_behaviour[model_idx]
            return self.beh_net(behavioural)

        # Hybrid: fuse ID (or zero if unseen), metadata, and behavioural embeddings
        assert self.meta_net is not None and self.beh_net is not None and self.fusion is not None
        batch_size = (
            model_idx.shape[0]
            if model_idx is not None
            else (metadata.shape[0] if metadata is not None else behavioural.shape[0])
        )
        device = self.id_embedding.weight.device
        id_vec = (
            self.id_embedding(model_idx)
            if model_idx is not None
            else torch.zeros(batch_size, self.emb_dim, device=device)
        )
        meta_in = metadata if metadata is not None else self.model_metadata[model_idx]
        beh_in = behavioural if behavioural is not None else self.model_behaviour[model_idx]
        return self.fusion(torch.cat([id_vec, self.meta_net(meta_in), self.beh_net(beh_in)], dim=-1))

    def forward(self, model_idx: torch.Tensor) -> torch.Tensor:
        return self.forward_from_features(model_idx=model_idx)
