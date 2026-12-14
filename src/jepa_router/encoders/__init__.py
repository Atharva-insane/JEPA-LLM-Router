"""Pretrained text, context, EMA target, and model representation encoders."""

from jepa_router.encoders.context import ContextEncoder, ResidualBlock
from jepa_router.encoders.model_repr import ModelRepresentationEncoder
from jepa_router.encoders.target import TargetEncoder, compute_ema_tau
from jepa_router.encoders.text import (
    BaseTextEncoder,
    HashingTextEncoder,
    HuggingFaceTextEncoder,
    build_text_encoder,
)

__all__ = [
    "BaseTextEncoder",
    "ContextEncoder",
    "HashingTextEncoder",
    "HuggingFaceTextEncoder",
    "ModelRepresentationEncoder",
    "ResidualBlock",
    "TargetEncoder",
    "build_text_encoder",
    "compute_ema_tau",
]
