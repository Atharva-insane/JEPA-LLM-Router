"""Conditional predictors, probabilistic heads, and unified JEPA backbone."""

from jepa_router.models.heads import (
    CostLatencyHead,
    JEPARouterModel,
    QualityHead,
    RouterPredictionBatch,
)
from jepa_router.models.jepa import JEPABackbone, extract_query_meta_tensor
from jepa_router.models.predictors import (
    ConcatMLPPredictor,
    ConditionalTransformerPredictor,
    FiLMPredictor,
    build_predictor,
)
from jepa_router.models.probabilistic import (
    DeterministicPredictorWrapper,
    EnsemblePredictor,
    GaussianLatentPredictor,
    MixtureLatentPredictor,
    ProbabilisticPrediction,
    build_probabilistic_predictor,
)
from jepa_router.losses.jepa_losses import gaussian_nll, mixture_nll
from jepa_router.models.trainer import (
    train_jepa_stage1,
    train_jepa_stage2,
    train_supervised_same_arch,
)

__all__ = [
    "ConcatMLPPredictor",
    "ConditionalTransformerPredictor",
    "CostLatencyHead",
    "DeterministicPredictorWrapper",
    "EnsemblePredictor",
    "FiLMPredictor",
    "GaussianLatentPredictor",
    "JEPABackbone",
    "JEPARouterModel",
    "MixtureLatentPredictor",
    "ProbabilisticPrediction",
    "QualityHead",
    "RouterPredictionBatch",
    "build_predictor",
    "build_probabilistic_predictor",
    "extract_query_meta_tensor",
    "gaussian_nll",
    "mixture_nll",
    "train_jepa_stage1",
    "train_jepa_stage2",
    "train_supervised_same_arch",
]
