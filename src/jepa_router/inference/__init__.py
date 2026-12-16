"""Modular inference router, provider adapters, client execution, and feedback logging."""

from jepa_router.inference.execution import InferenceExecutor
from jepa_router.inference.model_client import ClientCallResult, ModelClient
from jepa_router.inference.provider_adapters import (
    BaseProviderAdapter,
    CallableProviderAdapter,
    ProviderResponse,
    SimulatedProviderAdapter,
)
from jepa_router.inference.request_context import ExecutionResult, RequestContext
from jepa_router.inference.response_logger import ExperienceEntry, ResponseLogger
from jepa_router.inference.router import (
    BaselinePredictorAdapter,
    InferenceRouter,
    JEPAPredictorAdapter,
    PredictorAdapter,
)

__all__ = [
    "BaseProviderAdapter",
    "BaselinePredictorAdapter",
    "CallableProviderAdapter",
    "ClientCallResult",
    "ExecutionResult",
    "ExperienceEntry",
    "InferenceExecutor",
    "InferenceRouter",
    "JEPAPredictorAdapter",
    "ModelClient",
    "PredictorAdapter",
    "ProviderResponse",
    "RequestContext",
    "ResponseLogger",
    "SimulatedProviderAdapter",
]
