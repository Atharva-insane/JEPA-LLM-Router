"""Milestone 5 acceptance tests: zero-shot, unsupervised, and few-shot unseen-LLM onboarding."""

from __future__ import annotations

import numpy as np
import pytest

from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits
from jepa_router.losses import JEPAPretrainObjective
from jepa_router.models import JEPABackbone, JEPARouterModel, train_jepa_stage1, train_jepa_stage2
from jepa_router.onboarding import onboard_new_model
from jepa_router.utils import seed_everything


def _meta_for_mat(ds_obj, qids: np.ndarray) -> np.ndarray:
    by_q = {
        r.query_id: r.metadata["pre_invocation_features"]
        for r in ds_obj.records
        if "pre_invocation_features" in r.metadata
    }
    return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)


def _setup_world_and_router(seed: int = 0):
    seed_everything(seed)
    gen = SyntheticWorldGenerator("specialist_ecosystem")
    seen_ids = gen.registry.seen_model_ids
    unseen_id = gen.registry.unseen_model_ids[0]
    unseen_spec = gen.registry.get(unseen_id)

    ds_seen = gen.generate(260, seed=100 + seed, include_unseen_models=False, label_rate=1.0)
    splits = create_splits(ds_seen, strategy="group", seed=seed)
    prep = DatasetPreprocessor().fit(splits.pretrain)
    pre_ds = prep.transform(splits.pretrain)
    sup_ds = prep.transform(splits.train_sup)

    # Strictly separate onboarding train & test datasets for the unseen model
    onb_train_raw = gen.generate(60, seed=700 + seed, only_models=[unseen_id], label_rate=1.0)
    onb_train_unlab_raw = gen.generate(60, seed=700 + seed, only_models=[unseen_id], label_rate=0.0)
    onb_test_raw = gen.generate(100, seed=800 + seed, include_unseen_models=True, label_rate=1.0)

    onb_train = prep.transform(onb_train_raw)
    onb_train_unlab = prep.transform(onb_train_unlab_raw)
    onb_test = prep.transform(onb_test_raw)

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
    )
    obj = JEPAPretrainObjective(prediction_loss="mse", regularizer="vicreg", reg_weight=0.15)
    train_jepa_stage1(backbone, pre_ds, seen_ids, obj, epochs=6, batch_size=64, seed=seed)

    router = JEPARouterModel(backbone, head_hidden_dim=64, num_quality_heads=3)
    train_jepa_stage2(router, sup_ds, seen_ids, steps=140, batch_size=64, seed=seed)
    return gen, seen_ids, unseen_spec, router, onb_train, onb_train_unlab, onb_test


def test_onboarding_modes_and_adapter_variants() -> None:
    _, seen_ids, unseen_spec, router, onb_train, onb_train_unlab, onb_test = _setup_world_and_router(seed=0)
    all_ids = seen_ids + [unseen_spec.model_id]
    te_mat = onb_test.to_query_matrix(all_ids)
    te_meta = _meta_for_mat(onb_test, te_mat["query_ids"])

    base_seen_pred = router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)

    # 1. Zero-shot metadata onboarding
    zs = onboard_new_model(router, unseen_spec, mode="zero_shot", adapter_type="embedding")
    zs_pred = zs.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
    assert zs_pred.quality_mean.shape == (len(te_mat["query_ids"]), len(all_ids))
    # Base seen-model predictions must remain bit-for-bit identical
    np.testing.assert_allclose(zs_pred.quality_mean[:, :-1], base_seen_pred.quality_mean, atol=1e-6)

    # 2. Unsupervised (q, r) onboarding with zero quality labels
    unsup = onboard_new_model(
        router,
        unseen_spec,
        mode="unsupervised",
        adapter_type="film",
        onboard_train_ds=onb_train_unlab,
        onboard_test_ds=onb_test,
        steps=100,
    )
    unsup_pred = unsup.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
    assert np.all((unsup_pred.quality_mean >= 0.0) & (unsup_pred.quality_mean <= 1.0))

    # 3. Few-shot onboarding across all 5 adapter mechanisms
    for adapter in ("embedding", "embedding_proj", "film", "lora", "supervised"):
        adapted = onboard_new_model(
            router,
            unseen_spec,
            mode="few_shot",
            adapter_type=adapter,  # type: ignore[arg-type]
            onboard_train_ds=onb_train,
            onboard_test_ds=onb_test,
            steps=100,
            seed=0,
        )
        pred = adapted.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
        assert pred.quality_mean.shape == (len(te_mat["query_ids"]), len(all_ids))
        assert np.all(np.isfinite(pred.quality_mean))
        np.testing.assert_allclose(pred.quality_mean[:, :-1], base_seen_pred.quality_mean, atol=1e-6)


def test_onboarding_leakage_guard() -> None:
    _, _, unseen_spec, router, onb_train, _, onb_test = _setup_world_and_router(seed=1)
    # Passing overlapping split_group between train and test must raise ValueError
    with pytest.raises(ValueError, match="Data leakage detected"):
        onboard_new_model(
            router,
            unseen_spec,
            mode="few_shot",
            adapter_type="embedding",
            onboard_train_ds=onb_test,
            onboard_test_ds=onb_test,
            steps=10,
        )
    # Using supervised adapter in unsupervised mode must raise ValueError
    with pytest.raises(ValueError, match="unsupervised"):
        onboard_new_model(
            router,
            unseen_spec,
            mode="unsupervised",
            adapter_type="supervised",
            onboard_train_ds=onb_train,
            steps=10,
        )
