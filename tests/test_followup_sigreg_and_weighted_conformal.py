"""Tests for covariate-reweighted split conformal calibration and SIGReg + calibrated-BCE variant."""

from __future__ import annotations

import numpy as np

from experiments.experiment import ExperimentConfig
from experiments.pipeline import ExperimentPipeline
from jepa_router.uncertainty import SplitConformalCalibrator, WeightedSplitConformalCalibrator, conformal_coverage_and_width


def test_weighted_conformal_widens_under_covariate_shift() -> None:
    rng = np.random.default_rng(0)
    cal_x = rng.normal(0.0, 1.0, size=(200, 4))
    y_pred_cal = np.clip(0.8 - 0.05 * np.linalg.norm(cal_x, axis=1), 0.1, 0.95)
    noise_cal = rng.normal(0.0, 0.04 + 0.02 * np.linalg.norm(cal_x, axis=1))
    y_true_cal = np.clip(y_pred_cal + noise_cal, 0.0, 1.0)
    sig_cal = np.full(200, 0.05)

    # Shifted target region with larger variance/residuals
    tgt_x = rng.normal(2.2, 1.0, size=(150, 4))
    y_pred_tgt = np.clip(0.8 - 0.05 * np.linalg.norm(tgt_x, axis=1), 0.1, 0.95)
    noise_tgt = rng.normal(0.0, 0.10, size=150)
    y_true_tgt = np.clip(y_pred_tgt + noise_tgt, 0.0, 1.0)
    sig_tgt = np.full(150, 0.05)

    unw = SplitConformalCalibrator(alpha=0.10).fit(y_true_cal, y_pred_cal, sig_cal, split_name="cal")
    l_unw, u_unw = unw.predict_bounds(y_pred_tgt, sig_tgt)
    m_unw = conformal_coverage_and_width(y_true_tgt, l_unw, u_unw)

    wcal = WeightedSplitConformalCalibrator(alpha=0.10).fit(
        y_true_cal, y_pred_cal, sig_cal, cal_x, split_name="cal"
    )
    l_w, u_w = wcal.predict_bounds(y_pred_tgt, sig_tgt, tgt_x)
    m_w = conformal_coverage_and_width(y_true_tgt, l_w, u_w)

    assert m_w["mean_width"] >= m_unw["mean_width"] - 1e-4
    assert m_w["coverage"] >= m_unw["coverage"] - 1e-4


def test_jepa_sigreg_calibrated_variant_runs(tmp_path) -> None:
    cfg = ExperimentConfig(
        experiment_name="sigreg_cal_smoke",
        hypothesis="SIGReg + ranking_loss_weight=0.0 works end-to-end.",
        dataset_world="specialist_ecosystem",
        n_queries=90,
        seeds=[0],
        methods=["jepa_sigreg_calibrated", "jepa"],
        pretrain_epochs=2,
        stage2_steps=20,
        batch_size=32,
        reference_method="jepa_sigreg_calibrated",
        output_dir=str(tmp_path),
    )
    rep = ExperimentPipeline(cfg).run()
    assert len(rep.results) == 2
