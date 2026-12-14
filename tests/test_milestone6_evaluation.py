"""Milestone 6 acceptance tests: baselines, routing constraints, metrics, and statistical tests."""

from __future__ import annotations

import numpy as np
import pytest

from jepa_router.baselines import (
    CheapestRouter,
    FrozenEmbeddingRegressionRouter,
    KNNRouter,
    LogisticRegressionRouter,
    OrdinaryLatentRegressionRouter,
    RandomRouter,
    RuleBasedRouter,
    StrongestRouter,
    SupervisedMLPRouter,
    SupervisedSameArchRouter,
    SupervisedTransformerRouter,
    XGBoostRouter,
)
from jepa_router.config import RoutingConfig
from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits
from jepa_router.evaluation import (
    bootstrap_ci,
    compute_ranking_metrics,
    compute_regret,
    evaluate_predictions_on_dataset,
    matrix_meta_for_dataset,
    paired_comparison,
)
from jepa_router.routing import RoutingEngine
from jepa_router.uncertainty.estimators import UncertaintyBundle
from jepa_router.utils import seed_everything


def test_all_twelve_baselines_fit_and_predict() -> None:
    seed_everything(0)
    gen = SyntheticWorldGenerator("balanced_general")
    seen_ids = gen.registry.seen_model_ids
    ds = gen.generate(180, seed=10, label_rate=1.0)
    splits = create_splits(ds, strategy="group", seed=0)
    prep = DatasetPreprocessor().fit(splits.pretrain)
    pre_ds = prep.transform(splits.pretrain)
    sup_ds = prep.transform(splits.train_sup)
    te_ds = prep.transform(splits.test)

    te_mat = te_ds.to_query_matrix(seen_ids)
    te_meta = matrix_meta_for_dataset(te_ds, te_mat["query_ids"])

    baselines = [
        RandomRouter(seed=0),
        CheapestRouter(),
        StrongestRouter(),
        RuleBasedRouter(),
        KNNRouter(k=5),
        LogisticRegressionRouter(),
        XGBoostRouter(seed=0),
        FrozenEmbeddingRegressionRouter(),
        SupervisedMLPRouter(steps=60, seed=0),
        SupervisedTransformerRouter(steps=60, seed=0),
        SupervisedSameArchRouter(steps=60, seed=0),
    ]
    for router in baselines:
        router.fit(sup_ds, seen_ids)
        preds = router.predict_quality(
            te_mat["query_emb"],
            query_texts=te_mat["query_texts"].tolist(),
            query_meta=te_meta,
        )
        assert preds.shape == te_mat["quality"].shape
        assert np.all(np.isfinite(preds))
        assert np.all((preds >= 0.0) & (preds <= 1.0))

    ord_reg = OrdinaryLatentRegressionRouter(pretrain_epochs=2, stage2_steps=40, seed=0).fit_two_stage(
        pre_ds, sup_ds, seen_ids
    )
    ord_preds = ord_reg.predict_quality(te_mat["query_emb"], query_meta=te_meta)
    assert ord_preds.shape == te_mat["quality"].shape


def test_routing_engine_constraints_cascade_and_abstention() -> None:
    q_hat = np.array(
        [
            [0.60, 0.85, 0.96],
            [0.90, 0.91, 0.92],
            [0.40, 0.45, 0.50],
        ],
        dtype=np.float32,
    )
    c_usd = np.array(
        [
            [0.0002, 0.0010, 0.0100],
            [0.0002, 0.0010, 0.0100],
            [0.0002, 0.0010, 0.0100],
        ],
        dtype=np.float32,
    )
    lat = np.array(
        [
            [100.0, 220.0, 450.0],
            [100.0, 220.0, 450.0],
            [100.0, 220.0, 450.0],
        ],
        dtype=np.float32,
    )
    unc = UncertaintyBundle(
        aleatoric=np.full_like(q_hat, 0.05),
        epistemic=np.full_like(q_hat, 0.05),
        ood_query=np.array([0.2, 0.2, 5.0], dtype=np.float32),
        ood=np.repeat(np.array([[0.2], [0.2], [5.0]], dtype=np.float32), 3, axis=1),
        total_std=np.full_like(q_hat, 0.07),
        quality_lcb=np.clip(q_hat - 0.12, 0.0, 1.0),
        failure_prob=np.array([[0.30, 0.10, 0.02], [0.05, 0.04, 0.02], [0.50, 0.40, 0.30]], dtype=np.float32),
    )

    # Budget + latency + OOD abstention constraints
    engine = RoutingEngine(
        RoutingConfig(
            cost_weight=20.0,
            risk_weight=0.5,
            max_cost_usd=0.005,
            max_latency_ms=300.0,
            min_quality_lcb=0.45,
            ood_abstain_threshold=2.0,
        )
    )
    dec = engine.decide(q_hat, c_usd, lat, uncertainty=unc, available_mask=np.array([True, True, True]))
    # Model 2 exceeds budget/latency, row 2 exceeds OOD threshold -> abstain (-1)
    assert dec.chosen_model_idx[0] == 1
    assert dec.chosen_model_idx[1] in (0, 1)
    assert dec.abstained[2] and dec.chosen_model_idx[2] == -1

    # Cascade test: row 1 is confident on cheapest model (fail_prob=0.05 -> conf=0.95 >= 0.85), row 0 escalates
    casc_engine = RoutingEngine(
        RoutingConfig(enable_cascade=True, cascade_confidence_threshold=0.85, risk_weight=0.0)
    )
    cdec = casc_engine.decide(q_hat[:2], c_usd[:2], lat[:2], uncertainty=UncertaintyBundle(
        aleatoric=unc.aleatoric[:2],
        epistemic=unc.epistemic[:2],
        ood_query=unc.ood_query[:2],
        ood=unc.ood[:2],
        total_std=unc.total_std[:2],
        failure_prob=unc.failure_prob[:2],
    ))
    assert cdec.chosen_model_idx[1] == 0 and not cdec.escalated[1]
    assert cdec.chosen_model_idx[0] == 2 and cdec.escalated[0]


def test_metrics_and_statistical_tests() -> None:
    rng = np.random.default_rng(0)
    q_true = rng.uniform(0.2, 0.95, size=(50, 4)).astype(np.float32)
    cost = np.tile(np.array([0.0002, 0.001, 0.002, 0.008], dtype=np.float32), (50, 1))

    assert compute_regret(q_true, q_true, cost) == pytest.approx(0.0, abs=1e-7)
    rank = compute_ranking_metrics(q_true, q_true)
    assert rank["kendall_tau"] == pytest.approx(1.0)
    assert rank["spearman_rho"] == pytest.approx(1.0)
    assert rank["top1_acc"] == pytest.approx(1.0)

    a = np.array([0.02, 0.03, 0.025, 0.022, 0.028])
    b = np.array([0.06, 0.07, 0.065, 0.062, 0.068])
    ci = bootstrap_ci(a, n_bootstrap=300, seed=0)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    cmp_res = paired_comparison(a, b, n_bootstrap=300, seed=0)
    assert cmp_res["mean_diff"] < 0.0
    assert cmp_res["ttest_pvalue"] < 0.01
