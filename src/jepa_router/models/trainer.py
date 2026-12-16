"""Backward-compatible re-exports delegating to `jepa_router.training`."""

from jepa_router.training.downstream import train_jepa_stage2, train_supervised_same_arch
from jepa_router.training.pretraining import train_jepa_stage1

__all__ = [
    "train_jepa_stage1",
    "train_jepa_stage2",
    "train_supervised_same_arch",
]
