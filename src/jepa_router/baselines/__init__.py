"""Classical, supervised neural, frozen-embedding, and non-EMA baseline routers."""

from jepa_router.baselines.classical import (
    BaseRouterBaseline,
    CheapestRouter,
    FrozenEmbeddingRegressionRouter,
    KNNRouter,
    LogisticRegressionRouter,
    RandomRouter,
    RuleBasedRouter,
    StrongestRouter,
    XGBoostRouter,
)
from jepa_router.baselines.neural import (
    OrdinaryLatentRegressionRouter,
    SupervisedMLPRouter,
    SupervisedSameArchRouter,
    SupervisedTransformerRouter,
)

__all__ = [
    "BaseRouterBaseline",
    "CheapestRouter",
    "FrozenEmbeddingRegressionRouter",
    "KNNRouter",
    "LogisticRegressionRouter",
    "OrdinaryLatentRegressionRouter",
    "RandomRouter",
    "RuleBasedRouter",
    "StrongestRouter",
    "SupervisedMLPRouter",
    "SupervisedSameArchRouter",
    "SupervisedTransformerRouter",
    "XGBoostRouter",
]
