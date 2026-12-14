"""Zero-shot, unsupervised, and few-shot onboarding for unseen LLMs."""

from jepa_router.onboarding.adapters import (
    LatentAdapter,
    OnboardedRouter,
    SupervisedNewModelHead,
    onboard_new_model,
)

__all__ = [
    "LatentAdapter",
    "OnboardedRouter",
    "SupervisedNewModelHead",
    "onboard_new_model",
]
