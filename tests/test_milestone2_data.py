"""Milestone 2 acceptance tests: synthetic worlds, real ingestion, splits, and anti-leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jepa_router.data import (
    WORLD_SPECS,
    DatasetPreprocessor,
    ModelSpec,
    RoutingDataset,
    SyntheticWorldGenerator,
    assert_no_leakage,
    create_splits,
    load_dataset_file,
    load_wide_routerbench,
    save_dataset_jsonl,
)


def test_model_spec_token_cost_usd() -> None:
    spec = ModelSpec(
        model_id="test-llm",
        input_cost_per_1m_usd=2.0,
        output_cost_per_1m_usd=6.0,
    )
    cost = spec.compute_cost_usd(input_tokens=500, output_tokens=250)
    # 500/1e6 * 2.0 + 250/1e6 * 6.0 = 0.001 + 0.0015 = 0.0025
    assert cost == pytest.approx(0.0025)
    assert spec.metadata_vector().shape == (8,)


def test_independent_worlds_and_unlabeled_generation() -> None:
    assert set(WORLD_SPECS.keys()) == {"balanced_general", "specialist_ecosystem", "multimodal_shifted"}
    for wid in WORLD_SPECS:
        gen = SyntheticWorldGenerator(wid)
        ds_unlab = gen.generate(40, seed=1, split_name="pretrain", label_rate=0.0)
        assert len(ds_unlab) == 40 * len(gen.registry.seen_model_ids)
        assert all(r.quality is None and r.quality_provenance == "none" for r in ds_unlab.records)
        assert all(r.cost_usd > 0 and r.latency_ms > 0 for r in ds_unlab.records)

        ds_all = gen.generate(30, seed=2, include_unseen_models=True)
        mat = ds_all.to_query_matrix()
        assert mat["quality"].shape == (30, len(gen.registry))
        assert mat["observed"].all()


def test_distribution_shift_regimes() -> None:
    gen = SyntheticWorldGenerator("balanced_general")
    iid = gen.generate(150, seed=10, regime="iid")
    task_sh = gen.generate(150, seed=11, regime="task_shift")
    diff_sh = gen.generate(150, seed=12, regime="difficulty_shift")
    ood_sh = gen.generate(150, seed=13, regime="ood_shift")
    ver_sh = gen.generate(60, seed=14, regime="version_shift")

    # Task shift increases code+math proportion
    iid_stem = np.mean([r.task_category in {"code", "math"} for r in iid.records])
    sh_stem = np.mean([r.task_category in {"code", "math"} for r in task_sh.records])
    assert sh_stem > iid_stem + 0.15

    # Difficulty shift increases mean query difficulty
    assert np.mean([r.difficulty for r in diff_sh.records]) > np.mean([r.difficulty for r in iid.records]) + 0.15

    # OOD shift shifts query embedding centroid significantly
    iid_q = np.stack([r.query_embedding for r in iid.records])
    ood_q = np.stack([r.query_embedding for r in ood_sh.records])
    assert np.linalg.norm(ood_q.mean(0) - iid_q.mean(0)) > 2.0

    # Version shift updates mid-70b version tag
    versions = {r.model_version for r in ver_sh.records if r.model_id == "mid-70b"}
    assert versions == {"v2-shifted"}


def test_group_and_temporal_splits_prevent_leakage() -> None:
    gen = SyntheticWorldGenerator("specialist_ecosystem")
    ds = gen.generate(120, seed=5, start_timestamp=1000.0, time_step=2.5)

    for strategy in ("group", "temporal", "hybrid"):
        splits = create_splits(ds, strategy=strategy, seed=5)
        split_map = {
            "pretrain": splits.pretrain,
            "train_sup": splits.train_sup,
            "val": splits.val,
            "cal": splits.cal,
            "test": splits.test,
        }
        assert_no_leakage(split_map, require_temporal_order=(strategy == "temporal"))
        total_records = sum(len(v) for v in split_map.values())
        assert total_records == len(ds)

    # Deliberately inject group leakage across splits and verify detector catches it
    leaked = RoutingDataset(
        splits.pretrain.records + [splits.test.records[0]],
        registry=ds.registry,
        split_name="pretrain",
    )
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_leakage({"pretrain": leaked, "test": splits.test})


def test_preprocessor_train_only_guard() -> None:
    gen = SyntheticWorldGenerator("balanced_general")
    ds = gen.generate(100, seed=7)
    splits = create_splits(ds, strategy="group", seed=7)

    prep = DatasetPreprocessor()
    for forbidden in (splits.val, splits.cal, splits.test):
        with pytest.raises(ValueError, match="Leakage guard"):
            prep.fit(forbidden)

    pre_scaled = prep.fit_transform(splits.pretrain)
    test_scaled = prep.transform(splits.test)

    pre_arr = pre_scaled.to_long_arrays()
    np.testing.assert_allclose(pre_arr["query_emb"].mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(pre_arr["response_emb"].mean(0), 0.0, atol=1e-4)
    assert test_scaled.records[0].metadata["preprocessor_train_fingerprint"] == splits.pretrain.fingerprint


def test_real_ingestion_jsonl_csv_and_wide_routerbench(tmp_path: Path) -> None:
    gen = SyntheticWorldGenerator("balanced_general")
    ds = gen.generate(15, seed=3, label_rate=0.6)
    jsonl_path = save_dataset_jsonl(ds, tmp_path / "logs.jsonl")
    loaded = load_dataset_file(jsonl_path, split_name="pretrain")
    assert len(loaded) == len(ds)
    assert sum(r.quality is None for r in loaded.records) == sum(r.quality is None for r in ds.records)
    assert loaded.has_embeddings()

    # Wide RouterBench-style ingestion with missing quality labels
    wide_df = pd.DataFrame(
        [
            {
                "sample_id": "rb_1",
                "prompt": "Write a binary search in Python.",
                "eval_name": "code",
                "m_small": 0.7,
                "m_small|model_response": "def bs(a, x): ...",
                "m_small|total_cost": 0.0002,
                "m_large": np.nan,
                "m_large|model_response": "Here is an optimal binary search...",
                "m_large|total_cost": 0.0040,
            }
        ]
    )
    wide_ds = load_wide_routerbench(wide_df, ["m_small", "m_large"], split_name="train_sup")
    assert len(wide_ds) == 2
    assert wide_ds.records[0].quality == pytest.approx(0.7)
    assert wide_ds.records[1].quality is None
    assert wide_ds.records[1].quality_provenance == "none"
    assert wide_ds.records[1].cost_usd == pytest.approx(0.0040)

    csv_path = tmp_path / "wide.csv"
    wide_df.to_csv(csv_path, index=False)
    loaded_csv = load_dataset_file(csv_path, wide_model_ids=["m_small", "m_large"], split_name="test")
    assert len(loaded_csv) == 2
