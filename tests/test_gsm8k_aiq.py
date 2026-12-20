"""Tests for RouterBench GSM8K honest cost computation, AIQ curve math, and JEPA vs RouteLLM sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jepa_router.integrations.routerbench_gsm8k import (
    compute_pareto_and_aiq,
    run_gsm8k_experiment,
    unwrap_prompt,
    unwrap_response,
)


def test_prompt_response_unwrap_preserves_question() -> None:
    raw = "['TASK: examples... Question: ex1 Answer: 1\\n\\n', 'Natalia sold 48 clips.']"
    full, q = unwrap_prompt(raw)
    assert "Natalia sold 48 clips." in full
    assert q == "Natalia sold 48 clips."
    assert unwrap_response("['Step 1... 72']") == "Step 1... 72"


def test_aiq_and_frontier_bounds() -> None:
    rng = np.random.default_rng(0)
    n = 100
    acc_slm = rng.integers(0, 2, size=n).astype(np.float64)
    acc_llm = np.maximum(acc_slm, rng.integers(0, 2, size=n).astype(np.float64))
    cost_slm = np.full(n, 0.0001)
    cost_llm = np.full(n, 0.0050)
    # Oracle-aligned score knows where LLM strictly improves over SLM
    oracle_like = (acc_llm - acc_slm) + rng.normal(0.0, 0.01, size=n)
    out = compute_pareto_and_aiq(oracle_like, acc_slm, acc_llm, cost_slm, cost_llm)
    assert out["aiq"] >= out["random_aiq"]
    assert 0.0 <= out["aiq"] <= out["oracle_aiq"] + 1e-6


def test_gsm8k_experiment_smoke_on_real_subset(tmp_path: Path) -> None:
    pkl = Path("benchmarks/routerbench_data/routerbench_5shot.pkl")
    if not pkl.exists():
        return
    res = run_gsm8k_experiment(
        pkl_path=pkl,
        cache_path=tmp_path / "cache.npz",
        out_dir=tmp_path / "out",
        reports_dir=tmp_path / "rep",
        seeds=[0],
        pretrain_epochs=2,
        stage2_steps=15,
        routellm_epochs=5,
        embed_backend="hashing",
        max_queries=150,
    )
    assert "mistral_vs_gpt4" in res["pairs"]
    assert "mistral_vs_gpt35" in res["pairs"]
    assert (tmp_path / "rep" / "gsm8k_aiq_report.md").exists()
    assert (tmp_path / "rep" / "figures" / "gsm8k_pareto_jepa_vs_routellm.png").exists()
