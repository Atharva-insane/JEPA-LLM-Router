"""Phase 3 & 5 tests: ExperimentPipeline, provenance, pre-invocation evaluation, and statistical correction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.experiment import ExperimentConfig
from experiments.pipeline import ExperimentPipeline
from experiments.results import ExperimentReport
from jepa_router.config import ProjectConfig
from jepa_router.evaluation.stats import (
    adjust_pvalues,
    cohens_d_paired,
    compare_multiple_methods,
    rank_biserial_paired,
)
from jepa_router.models.jepa import JEPABackbone


def test_statistical_correction_and_effect_sizes() -> None:
    p_raw = np.array([0.005, 0.02, 0.04, 0.40])
    p_holm = adjust_pvalues(p_raw, method="holm")
    p_bh = adjust_pvalues(p_raw, method="bh")
    assert np.allclose(p_holm, [0.02, 0.06, 0.08, 0.40])
    assert np.all(p_bh <= p_holm + 1e-12)
    assert np.all(p_holm >= p_raw - 1e-12)

    a = np.array([0.1, 0.2, 0.15, 0.3, 0.25])
    b = np.array([0.35, 0.42, 0.31, 0.55, 0.48])
    assert cohens_d_paired(a, b) < -3.0
    assert rank_biserial_paired(a, b) == -1.0

    comp = compare_multiple_methods({"ref": a, "worse1": b, "worse2": b + 0.1}, "ref", correction="holm")
    assert "ttest_pvalue_adj" in comp["worse1"]
    assert comp["worse1"]["ttest_pvalue_adj"] >= comp["worse1"]["ttest_pvalue"]


def test_disable_model_conditioning_zeros_model_repr() -> None:
    bb = JEPABackbone(
        num_models=3,
        query_dim=64,
        response_dim=64,
        disable_model_conditioning=True,
    )
    em = bb.encode_model(torch.tensor([0, 1, 2]))
    assert torch.allclose(em, torch.zeros_like(em))


def test_experiment_pipeline_provenance_and_no_leakage(tmp_path: Path) -> None:
    cfg_path = Path("experiments/configs/baseline_balanced.yaml")
    loaded = ExperimentConfig.from_yaml(cfg_path)
    assert loaded.config_hash() == ExperimentConfig.from_yaml(cfg_path).config_hash()

    tiny = ExperimentConfig(
        experiment_name="tiny_phase3_smoke",
        hypothesis="Test end-to-end orchestration and provenance.",
        dataset_world="balanced_general",
        n_queries=90,
        seeds=[0],
        methods=["oracle", "jepa", "jepa_no_cond", "frozen_ridge", "cheapest"],
        pretrain_epochs=2,
        stage2_steps=20,
        batch_size=32,
        output_dir=str(tmp_path),
        confirmatory=False,
    )
    report = ExperimentPipeline(tiny).run()
    assert len(report.results) == 5
    assert report.config_hash == tiny.config_hash()
    assert "regret_diff_ref_minus_other" in report.paired_comparisons

    jepa_res = next(r for r in report.results if r.method == "jepa")
    ridge_res = next(r for r in report.results if r.method == "frozen_ridge")
    assert jepa_res.checkpoint_hash != "none"
    assert ridge_res.checkpoint_hash != "none"
    assert jepa_res.dataset_fingerprint != ""

    # Strictly verify non-oracle methods did not use test oracle cost_usd during routing
    jepa_raw = np.load(report.raw_predictions_paths["jepa_seed0"])
    ridge_raw = np.load(report.raw_predictions_paths["frozen_ridge_seed0"])
    oracle_raw = np.load(report.raw_predictions_paths["oracle_seed0"])
    assert not np.allclose(jepa_raw["cost_hat"], jepa_raw["cost_usd"])
    assert not np.allclose(ridge_raw["cost_hat"], ridge_raw["cost_usd"])
    assert np.allclose(oracle_raw["cost_hat"], oracle_raw["cost_usd"])

    reloaded = ExperimentReport.load_json(tmp_path / "tiny_phase3_smoke" / "experiment_report.json")
    assert reloaded.experiment_name == report.experiment_name
    assert len(reloaded.results) == 5
