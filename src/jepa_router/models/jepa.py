"""Unified PyTorch JEPA architecture assembling encoders and conditional predictors."""

from __future__ import annotations

from typing import Any, Literal, Mapping

import numpy as np
import torch
import torch.nn as nn

from jepa_router.encoders.context import ContextEncoder
from jepa_router.encoders.model_repr import ModelRepresentationEncoder
from jepa_router.encoders.target import TargetEncoder
from jepa_router.models.probabilistic import ProbabilisticPrediction, build_probabilistic_predictor
from jepa_router.registry.model_registry import ModelRegistry
from jepa_router.data.schemas import RoutingDataset


class JEPABackbone(nn.Module):
    """Model-conditioned JEPA backbone (Context Encoder + EMA Target + Model Repr + Predictor)."""

    def __init__(
        self,
        *,
        num_models: int,
        query_dim: int,
        response_dim: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        meta_dim: int = 0,
        model_emb_dim: int = 32,
        model_repr_type: Literal["id", "metadata", "behavioural", "hybrid"] = "hybrid",
        model_metadata_dim: int = 8,
        predictor_type: Literal["concat_mlp", "film", "transformer"] = "film",
        probabilistic_mode: Literal["deterministic", "gaussian", "mixture", "ensemble"] = "deterministic",
        num_mixture_components: int = 4,
        ensemble_size: int = 5,
        dropout: float = 0.1,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        target_mode: Literal["query_plus_response", "response_only"] = "query_plus_response",
        disable_model_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.num_models = num_models
        self.query_dim = query_dim
        self.response_dim = response_dim
        self.latent_dim = latent_dim
        self.model_emb_dim = model_emb_dim
        self.probabilistic_mode = probabilistic_mode
        self.disable_model_conditioning = disable_model_conditioning

        self.context_encoder = ContextEncoder(
            query_dim=query_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            meta_dim=meta_dim,
            dropout=dropout,
        )
        self.target_encoder = TargetEncoder(
            self.context_encoder,
            response_dim=response_dim,
            target_mode=target_mode,
        )
        self.model_encoder = ModelRepresentationEncoder(
            num_models=num_models,
            emb_dim=model_emb_dim,
            repr_type=model_repr_type,
            metadata_dim=model_metadata_dim,
            behavioural_dim=2 * response_dim if model_repr_type in {"behavioural", "hybrid"} else 0,
        )
        self.predictor = build_probabilistic_predictor(
            predictor_type=predictor_type,
            probabilistic_mode=probabilistic_mode,
            latent_dim=latent_dim,
            model_emb_dim=model_emb_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            num_mixture_components=num_mixture_components,
            ensemble_size=ensemble_size,
        )

    def online_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters excluding the EMA target encoder."""
        params: list[nn.Parameter] = []
        params.extend(self.context_encoder.parameters())
        params.extend(self.model_encoder.parameters())
        params.extend(self.predictor.parameters())
        return params

    def populate_model_profiles(
        self,
        registry: ModelRegistry,
        model_ids: list[str],
        unlabeled_dataset: RoutingDataset | None = None,
    ) -> None:
        """Populate metadata and unlabelled-probe behavioural buffers from training logs."""
        meta_tensor = torch.from_numpy(registry.metadata_matrix(model_ids)).float()
        beh_tensor = None
        if self.model_encoder.behavioural_dim > 0 and unlabeled_dataset is not None:
            arrays = unlabeled_dataset.to_long_arrays(model_ids)
            if "response_emb" in arrays:
                beh_tensor = ModelRepresentationEncoder.compute_behavioural_profile(
                    torch.from_numpy(arrays["response_emb"]).float(),
                    torch.from_numpy(arrays["model_idx"]).long(),
                    num_models=len(model_ids),
                )
        self.model_encoder.set_model_profiles(metadata=meta_tensor, behavioural=beh_tensor)

    def encode_context(
        self,
        query: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode strictly pre-invocation query features."""
        return self.context_encoder(query, query_meta=query_meta)

    @torch.no_grad()
    def encode_target(
        self,
        query: torch.Tensor,
        response: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode post-invocation (query, response) into stop-gradient EMA target latent."""
        return self.target_encoder(response, query_emb=query, query_meta=query_meta)

    def encode_model(self, model_idx: torch.Tensor) -> torch.Tensor:
        """Look up or encode candidate model conditioning representation."""
        em = self.model_encoder(model_idx)
        if self.disable_model_conditioning:
            return torch.zeros_like(em)
        return em

    def predict(
        self,
        context: torch.Tensor,
        model_repr: torch.Tensor,
    ) -> ProbabilisticPrediction:
        """Predict response latent distribution from context latent s_x and model vector e_m."""
        return self.predictor(context, model_repr)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        """Unified backbone forward pass for a batch dict with query, model_idx, and optional response."""
        q = batch["query_emb"]
        m_idx = batch["model_idx"]
        q_meta = batch.get("query_meta")
        sx = self.encode_context(q, query_meta=q_meta)
        em = self.encode_model(m_idx)
        pred = self.predict(sx, em)
        out: dict[str, Any] = {"sx": sx, "em": em, "pred": pred}
        if "response_emb" in batch and batch["response_emb"] is not None:
            out["sy"] = self.encode_target(q, batch["response_emb"], query_meta=q_meta)
        return out

    def predict_latent(
        self,
        query_emb: torch.Tensor,
        model_idx: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ProbabilisticPrediction]:
        """Predict response representation s_y_hat from pre-invocation query + model."""
        sx = self.encode_context(query_emb, query_meta=query_meta)
        em = self.encode_model(model_idx)
        pred = self.predict(sx, em)
        return sx, pred

    def forward_pretrain(
        self,
        query_emb: torch.Tensor,
        model_idx: torch.Tensor,
        response_emb: torch.Tensor,
        query_meta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ProbabilisticPrediction, torch.Tensor]:
        """Compute online prediction (sx, pred) and stop-gradient EMA target sy."""
        sx, pred = self.predict_latent(query_emb, model_idx, query_meta=query_meta)
        sy = self.encode_target(query_emb, response_emb, query_meta=query_meta)
        return sx, pred, sy

    @torch.no_grad()
    def ema_step(self, tau: float) -> None:
        """Apply one EMA update step from online context encoder to target encoder."""
        self.target_encoder.ema_update(self.context_encoder, tau=tau)


def extract_query_meta_tensor(dataset: RoutingDataset) -> torch.Tensor | None:
    """Extract preprocessed pre-invocation query metadata tensor if present."""
    if not dataset.records:
        return None
    if "pre_invocation_features" not in dataset.records[0].metadata:
        return None
    arr = np.stack([r.metadata["pre_invocation_features"] for r in dataset.records], axis=0)
    return torch.from_numpy(arr.astype(np.float32))
