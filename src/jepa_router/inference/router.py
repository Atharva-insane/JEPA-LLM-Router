"""Modular inference router separating prediction, decision, execution, and feedback."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from jepa_router.baselines.classical import BaseRouterBaseline
from jepa_router.config import RoutingConfig
from jepa_router.data.preprocessing import DatasetPreprocessor
from jepa_router.data.schemas import RoutingRecord
from jepa_router.decision.selection import DecisionEngine
from jepa_router.decision.utility import (
    ModelPrediction,
    predictions_from_jepa_batch,
    predictions_from_matrices,
)
from jepa_router.encoders.text import BaseTextEncoder
from jepa_router.inference.execution import InferenceExecutor
from jepa_router.inference.model_client import ModelClient
from jepa_router.inference.provider_adapters import approx_tokens
from jepa_router.inference.request_context import ExecutionResult, RequestContext
from jepa_router.inference.response_logger import ResponseLogger
from jepa_router.models.heads import JEPARouterModel
from jepa_router.registry.model_registry import ModelRegistry
from jepa_router.uncertainty.calibration import FailureRiskCalibrator, SplitConformalCalibrator
from jepa_router.uncertainty.estimators import UncertaintyDecomposer


class PredictorAdapter(ABC):
    """Uniform prediction interface decoupling InferenceRouter from JEPA or baseline internals."""

    @abstractmethod
    def predict(self, ctx: RequestContext, model_ids: list[str]) -> list[ModelPrediction]:
        """Return standardized ModelPrediction entries for every candidate model."""


def _prepare_query_inputs(
    ctx: RequestContext,
    *,
    text_encoder: BaseTextEncoder | None,
    preprocessor: DatasetPreprocessor | None,
    need_meta: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract and scale strictly pre-invocation query embedding and metadata features."""
    if ctx.query_embedding is not None:
        q_raw = np.asarray(ctx.query_embedding, dtype=np.float32).reshape(1, -1)
    elif text_encoder is not None:
        q_raw = text_encoder.encode([ctx.query_text]).astype(np.float32)
    else:
        raise ValueError("Either ctx.query_embedding or text_encoder must be provided.")

    if preprocessor is not None and preprocessor.q_scaler is not None:
        q_emb = preprocessor.q_scaler.transform(q_raw)
    else:
        q_emb = q_raw

    q_meta = ctx.query_meta
    if q_meta is None and need_meta:
        rec = RoutingRecord(
            query_id=ctx.request_id,
            query_text=ctx.query_text,
            response_text="",
            model_id="placeholder",
            model_version="v1",
            quality=None,
            quality_provenance="none",
            latency_ms=0.0,
            input_tokens=approx_tokens(ctx.query_text),
            output_tokens=0,
            cost_usd=0.0,
            timestamp=ctx.timestamp,
        )
        raw_meta = DatasetPreprocessor.extract_pre_invocation_features(rec)[None]
        if preprocessor is not None and preprocessor.meta_scaler is not None:
            q_meta = preprocessor.meta_scaler.transform(raw_meta)
        else:
            q_meta = raw_meta
    elif q_meta is not None:
        q_meta = np.asarray(q_meta, dtype=np.float32).reshape(1, -1)
    return q_emb, q_meta


class JEPAPredictorAdapter(PredictorAdapter):
    """Wraps JEPARouterModel + optional uncertainty/conformal calibrators."""

    def __init__(
        self,
        router_model: JEPARouterModel,
        *,
        text_encoder: BaseTextEncoder | None = None,
        preprocessor: DatasetPreprocessor | None = None,
        decomposer: UncertaintyDecomposer | None = None,
        conformal: SplitConformalCalibrator | None = None,
        failure_calibrator: FailureRiskCalibrator | None = None,
        device: str = "cpu",
    ) -> None:
        self.router_model = router_model
        self.text_encoder = text_encoder
        self.preprocessor = preprocessor
        self.decomposer = decomposer
        self.conformal = conformal
        self.failure_calibrator = failure_calibrator
        self.device = device

    def predict(self, ctx: RequestContext, model_ids: list[str]) -> list[ModelPrediction]:
        q_emb, q_meta = _prepare_query_inputs(
            ctx,
            text_encoder=self.text_encoder,
            preprocessor=self.preprocessor,
            need_meta=self.router_model.backbone.context_encoder.meta_dim > 0,
        )
        batch = self.router_model.predict_all_models(
            q_emb, query_meta=q_meta, device=self.device
        )
        unc = None
        if self.decomposer is not None:
            unc = self.decomposer.decompose(batch, query_emb=q_emb)
            if self.failure_calibrator is not None:
                unc = self.failure_calibrator.annotate(
                    batch.quality_mean, unc, conformal=self.conformal
                )
            elif self.conformal is not None:
                lcb, ucb = self.conformal.predict_bounds(batch.quality_mean, unc.total_std)
                unc.quality_lcb = lcb
                unc.quality_ucb = ucb
        return predictions_from_jepa_batch(model_ids, batch, uncertainty=unc)[0]


class BaselinePredictorAdapter(PredictorAdapter):
    """Wraps any classical/neural BaseRouterBaseline using ModelRegistry cost/latency priors."""

    def __init__(
        self,
        baseline: BaseRouterBaseline,
        registry: ModelRegistry,
        *,
        text_encoder: BaseTextEncoder | None = None,
        preprocessor: DatasetPreprocessor | None = None,
        default_output_tokens: int = 128,
    ) -> None:
        self.baseline = baseline
        self.registry = registry
        self.text_encoder = text_encoder
        self.preprocessor = preprocessor
        self.default_output_tokens = default_output_tokens

    def predict(self, ctx: RequestContext, model_ids: list[str]) -> list[ModelPrediction]:
        q_emb, q_meta = _prepare_query_inputs(
            ctx,
            text_encoder=self.text_encoder,
            preprocessor=self.preprocessor,
            need_meta=(self.preprocessor is not None and self.preprocessor.meta_scaler is not None),
        )
        q_hat = self.baseline.predict_quality(q_emb, query_texts=[ctx.query_text], query_meta=q_meta)
        in_tok = approx_tokens(ctx.query_text)
        c_hat = self.registry.estimate_costs_usd(in_tok, self.default_output_tokens, model_ids)[None, :]
        l_hat = self.registry.estimate_latencies_ms(self.default_output_tokens, model_ids)[None, :]
        return predictions_from_matrices(model_ids, q_hat, c_hat, l_hat)[0]


class InferenceRouter:
    """End-to-end modular router: RequestContext -> Predict -> Decide -> Execute -> Feedback."""

    def __init__(
        self,
        registry: ModelRegistry,
        predictor: PredictorAdapter,
        *,
        model_ids: list[str] | None = None,
        routing_config: RoutingConfig | None = None,
        client: ModelClient | None = None,
        logger: ResponseLogger | None = None,
    ) -> None:
        self.registry = registry
        self.predictor = predictor
        self.model_ids = model_ids or registry.seen_model_ids or registry.model_ids
        self.default_config = routing_config or RoutingConfig()
        self.client = client or ModelClient(registry)
        self.executor = InferenceExecutor(self.client)
        self.logger = logger or ResponseLogger()

    def route(self, ctx: RequestContext, *, execute_llm: bool = True) -> ExecutionResult:
        """Select optimal model for RequestContext, optionally invoke LLM, and log experience."""
        t0 = time.perf_counter()
        predictions = self.predictor.predict(ctx, self.model_ids)
        engine = DecisionEngine(self.default_config, constraints=ctx.constraints)
        decision = engine.decide_from_predictions(
            [predictions],
            available_mask=self.registry.availability_array(self.model_ids),
            rate_limit_remaining=self.registry.rate_limits_array(self.model_ids),
        )
        router_lat_ms = float((time.perf_counter() - t0) * 1000.0)

        result = self.executor.execute(
            ctx,
            predictions,
            decision,
            router_latency_ms=router_lat_ms,
            execute_llm=execute_llm,
        )
        self.logger.log_execution(ctx, result)
        return result
