"""Phase 2 tests: unified backbone, training/, decision/, registry/, inference/, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from jepa_router.api import create_app
from jepa_router.baselines import FrozenEmbeddingRegressionRouter
from jepa_router.config import ProjectConfig
from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits
from jepa_router.decision import (
    CostEfficiencyUtility,
    DecisionEngine,
    LCBRiskUtility,
    ModelPrediction,
    RoutingConstraints,
    predictions_from_jepa_batch,
)
from jepa_router.encoders import HashingTextEncoder
from jepa_router.inference import (
    BaselinePredictorAdapter,
    CallableProviderAdapter,
    InferenceRouter,
    JEPAPredictorAdapter,
    ModelClient,
    RequestContext,
    ResponseLogger,
)
from jepa_router.models import JEPABackbone
from jepa_router.registry import ModelRegistry, ModelSpec
from jepa_router.training import TrainingOrchestrator
from jepa_router.utils import seed_everything


def test_unified_jepa_backbone_contract() -> None:
    seed_everything(0)
    backbone = JEPABackbone(
        num_models=3,
        query_dim=16,
        response_dim=12,
        latent_dim=24,
        hidden_dim=48,
        model_emb_dim=8,
        model_repr_type="id",
        predictor_type="film",
        probabilistic_mode="ensemble",
        ensemble_size=2,
    )
    backbone.eval()
    q = torch.randn(10, 16)
    m = torch.randint(0, 3, (10,))
    r = torch.randn(10, 12)

    sx = backbone.encode_context(q)
    sy = backbone.encode_target(q, r)
    em = backbone.encode_model(m)
    pred = backbone.predict(sx, em)
    out = backbone({"query_emb": q, "model_idx": m, "response_emb": r})

    assert sx.shape == (10, 24)
    assert sy.shape == (10, 24) and not sy.requires_grad
    assert torch.allclose(out["sx"], sx)
    assert torch.allclose(out["sy"], sy)
    assert torch.allclose(out["pred"].mean, pred.mean)


def test_centralized_registry_capabilities_and_versions() -> None:
    sp1 = ModelSpec("m1", model_version="v1", provider="openai", input_cost_per_1m_usd=1.0, output_cost_per_1m_usd=3.0, rate_limit_rpm=5)
    sp2 = ModelSpec("m2", model_version="v2", provider="local", available=False)
    reg = ModelRegistry([sp1, sp2])

    reg.register(ModelSpec("m1", model_version="v2", provider="openai"))
    assert len(reg.versions.versions_for("m1")) == 2
    assert reg.versions.active_version("m1") == "v2"

    reg.capability_profile("m1").update("code", 0.91)
    assert reg.capability_profile("m1").score_for_task("code") == pytest.approx(0.91)

    reg.consume_rate_limit("m1", 2)
    assert reg.rate_limits_array(["m1", "m2"])[0] == 3
    assert reg.availability_array(["m1", "m2"]).tolist() == [True, False]


def test_decision_layer_agnostic_to_predictor() -> None:
    preds = [
        [
            ModelPrediction("cheap", 0.72, 0.05, 0.0002, 90.0, 0.1, quality_lcb=0.64, failure_prob=0.08, epistemic_uncertainty=0.03),
            ModelPrediction("strong", 0.95, 0.03, 0.0080, 420.0, 0.1, quality_lcb=0.90, failure_prob=0.02, epistemic_uncertainty=0.02),
        ],
        [
            ModelPrediction("cheap", 0.65, 0.08, 0.0002, 90.0, 4.5, quality_lcb=0.52, failure_prob=0.35, epistemic_uncertainty=0.09),
            ModelPrediction("strong", 0.88, 0.06, 0.0080, 420.0, 4.5, quality_lcb=0.78, failure_prob=0.10, epistemic_uncertainty=0.06),
        ],
    ]
    engine = DecisionEngine(
        constraints=RoutingConstraints(max_cost_usd=0.005, ood_abstain_threshold=2.0),
        utility_fn=LCBRiskUtility(cost_weight=20.0),
    )
    dec = engine.decide_from_predictions(preds)
    assert dec.chosen_model_ids == ["cheap", None]
    assert dec.abstained.tolist() == [False, True]

    eff_engine = DecisionEngine(utility_fn=CostEfficiencyUtility(risk_weight=0.5))
    dec_eff = eff_engine.decide_from_predictions(preds)
    assert dec_eff.chosen_model_ids[0] == "cheap"


def test_training_orchestrator_inference_feedback_and_api(tmp_path: Path) -> None:
    seed_everything(0)
    gen = SyntheticWorldGenerator("balanced_general")
    seen_ids = gen.registry.seen_model_ids
    ds = gen.generate(220, seed=10, label_rate=1.0)
    splits = create_splits(ds, strategy="group", seed=0)
    prep = DatasetPreprocessor().fit(splits.pretrain)
    splits.pretrain = prep.transform(splits.pretrain)
    splits.train_sup = prep.transform(splits.train_sup)
    splits.val = prep.transform(splits.val)
    splits.cal = prep.transform(splits.cal)
    splits.test = prep.transform(splits.test)

    cfg = ProjectConfig(seed=0)
    cfg.encoder.latent_dim = 32
    cfg.encoder.hidden_dim = 64
    cfg.encoder.model_emb_dim = 16
    cfg.jepa.probabilistic_mode = "ensemble"
    cfg.jepa.ensemble_size = 3

    bundle = TrainingOrchestrator(cfg).run(
        splits,
        seen_ids,
        pretrain_epochs=4,
        stage2_steps=100,
        batch_size=64,
        checkpoint_dir=tmp_path / "ckpts",
    )
    assert bundle.checkpoint_path is not None and bundle.checkpoint_path.is_file()
    assert bundle.pretrain_result is not None and bundle.pretrain_result.train_time_sec > 0.0

    # Verify ModelPrediction conversion from JEPA batch
    te_mat = splits.test.to_query_matrix(seen_ids)
    te_batch = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_mat["query_meta"])
    te_unc = bundle.calibration.decomposer.decompose(te_batch, query_emb=te_mat["query_emb"])
    std_preds = predictions_from_jepa_batch(seen_ids, te_batch, uncertainty=te_unc)
    assert len(std_preds) == len(te_mat["query_ids"]) and len(std_preds[0]) == len(seen_ids)

    # Verify InferenceRouter + retry/fallback + feedback loop
    calls: list[str] = []

    def _flaky_provider(model_id: str, query_text: str) -> str:
        calls.append(model_id)
        if len(calls) <= 2:
            raise RuntimeError("transient timeout")
        return f"Answer from {model_id} to: {query_text[:20]}"

    reg = gen.registry
    # Ensure providers route through our callable adapter
    client = ModelClient(
        reg,
        default_adapter=CallableProviderAdapter(_flaky_provider),
        max_retries=2,
        backoff_sec=0.0,
    )
    exp_log = ResponseLogger(tmp_path / "experience.jsonl")
    adapter = JEPAPredictorAdapter(
        bundle.router,
        preprocessor=prep,
        decomposer=bundle.calibration.decomposer,
        conformal=bundle.calibration.conformal,
        failure_calibrator=bundle.calibration.failure_calibrator,
    )
    inf_router = InferenceRouter(
        reg,
        adapter,
        model_ids=seen_ids,
        client=client,
        logger=exp_log,
    )

    q_sample = splits.test.records[0]
    raw_q_emb = gen.generate(1, seed=99).records[0].query_embedding
    res = inf_router.route(
        RequestContext(query_text=q_sample.query_text, query_embedding=raw_q_emb, task_hint=q_sample.task_category)
    )
    assert res.selected_model_id is not None
    assert res.fallback_used is True
    assert res.response_text is not None and "Answer from" in res.response_text

    # Delayed feedback -> RoutingDataset conversion
    exp_log.record_quality_feedback(res.request_id, 0.88, provenance="human_eval")
    fb_ds = exp_log.to_routing_dataset(reg, split_name="train_sup")
    assert len(fb_ds) == 1 and fb_ds.records[0].quality == pytest.approx(0.88)

    # Also test BaselinePredictorAdapter + FastAPI TestClient using HashingTextEncoder
    hashing_enc = HashingTextEncoder(dim=gen.spec.d_query)
    ridge = FrozenEmbeddingRegressionRouter().fit(splits.train_sup, seen_ids)
    base_inf = InferenceRouter(
        reg,
        BaselinePredictorAdapter(ridge, reg, text_encoder=hashing_enc, preprocessor=prep),
        model_ids=seen_ids,
    )
    app = create_app(base_inf)
    tc = TestClient(app)
    assert tc.get("/health").status_code == 200
    assert len(tc.get("/models").json()) == len(seen_ids)
    route_resp = tc.post("/route", json={"query_text": "Implement a thread-safe queue in Python."})
    assert route_resp.status_code == 200
    rid = route_resp.json()["request_id"]
    fb_resp = tc.post("/feedback", json={"request_id": rid, "quality": 0.92})
    assert fb_resp.status_code == 200
    assert tc.post("/feedback", json={"request_id": "missing", "quality": 0.5}).status_code == 404
