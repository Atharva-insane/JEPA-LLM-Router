"""Integration tests for official LLMRouterBench loader, baselines, anti-leakage, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jepa_router.integrations.llmrouterbench import (
    AvengersProRouter,
    AvengersRouter,
    EmbedLLMMFRouter,
    FrugalGPTCascadeRouter,
    GraphRouterBaseline,
    LLMRouterBenchBestSingle,
    LLMRouterBenchRandom,
    RouterDCRouter,
    load_llmrouterbench_records,
    records_to_routing_dataset,
    split_llmrouterbench_dataset,
)
from jepa_router.integrations.llmrouterbench.runner import run_llmrouterbench_experiment


def _write_mini_lrb_bench(root: Path) -> Path:
    datasets = ["ds_math", "ds_code"]
    models = ["m_small", "m_coder", "m_reason"]
    for ds in datasets:
        for m in models:
            p = root / ds / m / f"{ds}-{m}-20260101_000000.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            recs = []
            for qi in range(15):
                is_math = ds == "ds_math"
                score = 1.0 if ((is_math and m == "m_reason") or ((not is_math) and m == "m_coder")) else 0.25
                cost = 0.0005 if m == "m_small" else (0.0015 if m == "m_coder" else 0.0030)
                recs.append({
                    "index": qi,
                    "origin_query": f"{'Solve integral equation' if is_math else 'Implement python binary tree'} sample {qi}",
                    "prompt": f"Prompt {ds} {qi}",
                    "prediction": "42" if is_math else "def f(): pass",
                    "raw_output": f"Detailed solution by {m} on {ds} {qi}",
                    "ground_truth": "42",
                    "score": score,
                    "prompt_tokens": 50 + qi,
                    "completion_tokens": 80 + qi,
                    "cost": cost,
                })
            p.write_text(json.dumps({"dataset_name": ds, "split": "test", "model_name": m, "records": recs}), encoding="utf-8")
    return root


def test_lrb_loader_leak_free_splits_and_baselines(tmp_path: Path) -> None:
    bench_dir = _write_mini_lrb_bench(tmp_path / "bench")
    recs = load_llmrouterbench_records(bench_dir)
    assert len(recs) == 2 * 3 * 15
    ds = records_to_routing_dataset(recs, text_dim=32)
    splits, _ = split_llmrouterbench_dataset(ds, seed=0)

    # Disjoint prompt groups across train vs cal/test
    pre_q = set(splits.pretrain.unique_query_ids())
    te_q = set(splits.test.unique_query_ids())
    assert pre_q.isdisjoint(te_q)
    assert len(te_q) > 0

    mids = ds.registry.model_ids
    te_mat = splits.test.to_query_matrix(mids)
    for b in (
        LLMRouterBenchRandom(),
        LLMRouterBenchBestSingle(),
        AvengersRouter(n_clusters=3),
        AvengersProRouter(n_clusters=3),
        EmbedLLMMFRouter(steps=15),
        RouterDCRouter(steps=15),
        GraphRouterBaseline(steps=15),
        FrugalGPTCascadeRouter(),
    ):
        b.fit(splits.pretrain, mids)
        pred = b.predict_quality(te_mat["query_emb"])
        assert pred.shape == te_mat["quality"].shape
        assert np.all(np.isfinite(pred))


def test_lrb_runner_end_to_end_on_mini_bench(tmp_path: Path) -> None:
    bench_dir = _write_mini_lrb_bench(tmp_path / "bench")
    cfg = {
        "data": {
            "results_dir": str(bench_dir),
            "text_dim": 32,
            "allow_hashing_fallback": True,
            "train_ratio": 0.65,
            "val_ratio": 0.10,
            "cal_ratio": 0.10,
            "seed": 0,
        },
        "evaluation": {"seeds": [0], "pretrain_epochs": 2, "stage2_steps": 12, "batch_size": 16},
        "output_dir": str(tmp_path / "out"),
        "reports_dir": str(tmp_path / "rep"),
    }
    res = run_llmrouterbench_experiment(cfg, fast=True)
    assert "JEPA-SIGReg" in res["aggregated"]
    assert "Avengers-Pro" in res["aggregated"]
    assert (tmp_path / "out" / "llmrouterbench_results.json").exists()
    assert (tmp_path / "rep" / "llmrouterbench_report.md").exists()
