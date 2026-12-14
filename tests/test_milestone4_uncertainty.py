"""Milestone 4 acceptance tests: quality/ranking heads, uncertainty decomposition, and calibration."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits
from jepa_router.losses import JEPAPretrainObjective
from jepa_router.models import (
    JEPABackbone,
    JEPARouterModel,
    extract_query_meta_tensor,
    train_jepa_stage1,
    train_jepa_stage2,
)
from jepa_router.uncertainty import (
    FailureRiskCalibrator,
    SplitConformalCalibrator,
    UncertaintyDecomposer,
    brier_score,
    conformal_coverage_and_width,
    expected_calibration_error,
    ood_detection_metrics,
    selective_risk_coverage_aurc,
)
from jepa_router.utils import seed_everything


def _build_trained_router(seed: int = 0):
    seed_everything(seed)
    gen = SyntheticWorldGenerator("balanced_general")
    ds = gen.generate(300, seed=100 + seed, label_rate=1.0)
    splits = create_splits(ds, strategy="group", seed=seed)
    prep = DatasetPreprocessor().fit(splits.pretrain)
    pre_ds = prep.transform(splits.pretrain)
    sup_ds = prep.transform(splits.train_sup)
    cal_ds = prep.transform(splits.cal)
    te_ds = prep.transform(splits.test)
    ood_ds = prep.transform(gen.generate(80, seed=500 + seed, regime="ood_shift"))
    seen_ids = gen.registry.seen_model_ids

    backbone = JEPABackbone(
        num_models=len(seen_ids),
        query_dim=gen.spec.d_query,
        response_dim=gen.spec.d_resp,
        latent_dim=48,
        hidden_dim=96,
        meta_dim=4,
        model_emb_dim=16,
        model_repr_type="hybrid",
        predictor_type="film",
        probabilistic_mode="gaussian",
    )
    obj = JEPAPretrainObjective(prediction_loss="nll", regularizer="vicreg", reg_weight=0.15)
    train_jepa_stage1(backbone, pre_ds, seen_ids, obj, epochs=6, batch_size=64, seed=seed)

    router = JEPARouterModel(backbone, head_hidden_dim=64, num_quality_heads=4)
    hist = train_jepa_stage2(router, sup_ds, seen_ids, steps=160, batch_size=64, seed=seed)
    return gen, seen_ids, prep, pre_ds, sup_ds, cal_ds, te_ds, ood_ds, router, hist


def test_quality_head_training_and_preinvocation_inference() -> None:
    _, seen_ids, _, _, sup_ds, _, te_ds, _, router, hist = _build_trained_router(seed=0)
    assert hist["quality_loss"][-1] < hist["quality_loss"][0]

    te_mat = te_ds.to_query_matrix(seen_ids)
    # Strip response embeddings at inference to guarantee zero post-invocation dependency
    pred = router.predict_all_models(te_mat["query_emb"])
    assert pred.quality_mean.shape == te_mat["quality"].shape
    assert np.all((pred.quality_mean >= 0.0) & (pred.quality_mean <= 1.0))
    assert np.all(pred.pred_cost_usd > 0.0)
    assert np.all(pred.pred_latency_ms > 0.0)
    assert pred.quality_epi_var.mean() > 0.0
    assert pred.latent_alea_var.mean() > 0.0


def test_uncertainty_decomposition_ood_and_conformal_calibration() -> None:
    _, seen_ids, _, pre_ds, sup_ds, cal_ds, te_ds, ood_ds, router, _ = _build_trained_router(seed=1)

    pre_mat = pre_ds.to_query_matrix(seen_ids)
    cal_mat = cal_ds.to_query_matrix(seen_ids)
    te_mat = te_ds.to_query_matrix(seen_ids)
    ood_mat = ood_ds.to_query_matrix(seen_ids)

    def _meta_for_mat(ds_obj, qids):
        by_q = {r.query_id: r.metadata["pre_invocation_features"] for r in ds_obj.records if "pre_invocation_features" in r.metadata}
        return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)

    pre_pred = router.predict_all_models(pre_mat["query_emb"], query_meta=_meta_for_mat(pre_ds, pre_mat["query_ids"]))
    cal_pred = router.predict_all_models(cal_mat["query_emb"], query_meta=_meta_for_mat(cal_ds, cal_mat["query_ids"]))
    te_pred = router.predict_all_models(te_mat["query_emb"], query_meta=_meta_for_mat(te_ds, te_mat["query_ids"]))
    ood_pred = router.predict_all_models(ood_mat["query_emb"], query_meta=_meta_for_mat(ood_ds, ood_mat["query_ids"]))

    decomp = UncertaintyDecomposer(ood_method="hybrid")
    with pytest.raises(ValueError, match="Leakage guard"):
        decomp.fit_ood(te_pred.sx, split_name="test")

    decomp.fit_ood(pre_pred.sx, query_emb_train=pre_mat["query_emb"], split_name="pretrain")
    cal_unc = decomp.decompose(cal_pred, query_emb=cal_mat["query_emb"])
    te_unc = decomp.decompose(te_pred, query_emb=te_mat["query_emb"])
    ood_unc = decomp.decompose(ood_pred, query_emb=ood_mat["query_emb"])

    # OOD queries must have clear separation from IID test queries
    ood_res = ood_detection_metrics(te_unc.ood_query, ood_unc.ood_query)
    assert ood_res["auroc"] > 0.80

    # Conformal calibrator leakage guard + coverage check
    conformal = SplitConformalCalibrator(alpha=0.10)
    with pytest.raises(ValueError, match="Leakage guard"):
        conformal.fit(te_mat["quality"], te_pred.quality_mean, te_unc.total_std, split_name="test")

    conformal.fit(cal_mat["quality"], cal_pred.quality_mean, cal_unc.total_std, split_name="cal")
    lcb, ucb = conformal.predict_bounds(te_pred.quality_mean, te_unc.total_std)
    cov = conformal_coverage_and_width(te_mat["quality"], lcb, ucb)
    assert cov["coverage"] >= 0.78  # small finite cal set ~30 queries * 4 models = 120 samples
    assert 0.0 < cov["mean_width"] <= 1.0

    # Failure risk calibration
    fail_cal = FailureRiskCalibrator(failure_threshold=0.15).fit(
        cal_mat["quality"], cal_pred.quality_mean, cal_unc, split_name="cal"
    )
    te_annotated = fail_cal.annotate(te_pred.quality_mean, te_unc, conformal=conformal)
    assert te_annotated.failure_prob is not None
    assert np.all((te_annotated.failure_prob >= 0.0) & (te_annotated.failure_prob <= 1.0))

    # Calibration and AURC sanity
    assert 0.0 <= expected_calibration_error(te_mat["quality"], te_pred.quality_mean) <= 1.0
    assert 0.0 <= brier_score(te_mat["quality"], te_pred.quality_mean) <= 1.0
    abs_err = np.abs(te_mat["quality"] - te_pred.quality_mean)
    assert selective_risk_coverage_aurc(abs_err, te_annotated.failure_prob) >= 0.0
