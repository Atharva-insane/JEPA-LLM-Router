"""JEPA-LLM-Router: Model-conditioned predictive representation learning for LLM routing."""

from jepa_router.config import (
    DataConfig,
    EncoderConfig,
    EvalConfig,
    JEPAConfig,
    LossConfig,
    OnboardingConfig,
    ProjectConfig,
    RoutingConfig,
    UncertaintyConfig,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "DataConfig",
    "EncoderConfig",
    "EvalConfig",
    "JEPAConfig",
    "LossConfig",
    "OnboardingConfig",
    "ProjectConfig",
    "RoutingConfig",
    "UncertaintyConfig",
]
