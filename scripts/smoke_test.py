"""Phase 7 End-to-End 12-Step Research Pipeline Smoke Test."""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.results import BenchmarkResult, ExperimentReport  # noqa: E402
from jepa_router.config import ProjectConfig, RoutingConfig  # noqa: E402
from jepa_router.data import DatasetPreprocessor, DatasetSplits, SyntheticWorldGenerator, create_splits  # noqa: E402
from jepa_router.decision import DecisionEngine  # noqa: E402
from jepa_router.evaluation import evaluate_router_predictions, matrix_meta_for_dataset  # noqa: E402
from jepa_router.losses import JEPAPretrainObjective  # noqa: E402
from jepa_router.models import JEPABackbone, JEPARouterModel, extract_query_meta_tensor  # noqa: E402
from jepa_router.training import fit_calibration_and_ood, train_jepa_stage2  # noqa: E402
from jepa_router.utils import (  # noqa: E402
    compute_config_fingerprint,
    get_git_revision,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)


def run_smoke_test(work_dir: Path | None = None) -> dict[str, object]:
    """Execute and assert all 12 required end-to-end smoke-test checks."""
    t0 = time.perf_counter()
    seed_everything(0)
    own_tmp = work_dir is None
    if own_tmp:
        tmp_obj = tempfile.TemporaryDirectory()
        root = Path(tmp_obj.name)
    else:
        tmp_obj = None
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Dataset loading
        gen = SyntheticWorldGenerator("balanced_general")
        seen_ids = gen.registry.seen_model_ids
        raw_ds = gen.generate(90, seed=0, only_models=seen_ids)
        splits = create_splits(raw_ds, strategy="group", seed=0)
        prep = DatasetPreprocessor().fit(splits.pretrain)
        splits_p = DatasetSplits(
            pretrain=prep.transform(splits.pretrain),
            train_sup=prep.transform(splits.train_sup),
            val=prep.transform(splits.val),
            cal=prep.transform(splits.cal),
            test=prep.transform(splits.test),
            manifest=splits.manifest,
        )
        assert len(splits_p.pretrain) > 0 and len(splits_p.test) > 0

        # 2. Model initialization
        cfg = ProjectConfig()
        first = splits_p.pretrain.records[0]
        assert first.query_embedding is not None and first.response_embedding is not None
        meta_dim = 4 if "pre_invocation_features" in first.metadata else 0
        backbone = JEPABackbone(
            num_models=len(seen_ids),
            query_dim=first.query_embedding.shape[0],
            response_dim=first.response_embedding.shape[0],
            latent_dim=cfg.encoder.latent_dim,
            hidden_dim=cfg.encoder.hidden_dim,
            meta_dim=meta_dim,
            model_emb_dim=cfg.encoder.model_emb_dim,
            predictor_type=cfg.jepa.predictor_type,
            probabilistic_mode=cfg.jepa.probabilistic_mode,
        )
        backbone.populate_model_profiles(splits_p.pretrain.registry, seen_ids, None)
        router = JEPARouterModel(backbone, head_hidden_dim=64, num_quality_heads=2)
        objective = JEPAPretrainObjective(prediction_loss="mse", regularizer="vicreg")

        # 3. One JEPA training iteration
        arr = splits_p.pretrain.to_long_arrays(seen_ids)
        bs = min(16, len(arr["query_emb"]))
        q_t = torch.from_numpy(arr["query_emb"][:bs]).float()
        r_t = torch.from_numpy(arr["response_emb"][:bs]).float()
        m_t = torch.from_numpy(arr["model_idx"][:bs]).long()
        meta_t = extract_query_meta_tensor(splits_p.pretrain)
        meta_b = meta_t[:bs] if meta_t is not None else None

        opt = torch.optim.AdamW(backbone.online_parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        out = backbone({"query_emb": q_t, "response_emb": r_t, "model_idx": m_t, "query_meta": meta_b})
        loss, _ = objective(out["sx"], out["pred"], out["sy"])
        loss.backward()
        opt.step()
        assert float(loss.item()) >= 0.0

        # 4. EMA target encoder update
        before_ema = [p.detach().clone() for p in backbone.target_encoder.trunk.parameters()]
        backbone.target_encoder.ema_update(backbone.context_encoder, tau=0.5)
        after_ema = [p.detach().clone() for p in backbone.target_encoder.trunk.parameters()]
        assert any(not torch.allclose(a, b) for a, b in zip(before_ema, after_ema))

        # 5. Downstream head training + held-out calibration
        train_jepa_stage2(router, splits_p.train_sup, seen_ids, steps=10, batch_size=32, seed=0)
        fit_calibration_and_ood(
            router,
            ood_fit_ds=splits_p.pretrain,
            cal_ds=splits_p.cal,
            model_ids=seen_ids,
        )

        # 6. Router prediction
        te_mat = splits_p.test.to_query_matrix(seen_ids)
        te_meta = matrix_meta_for_dataset(splits_p.test, te_mat["query_ids"])
        pred_batch = router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
        assert pred_batch.quality_mean.shape == te_mat["quality"].shape

        # 7. Model selection
        engine = DecisionEngine(RoutingConfig(cost_weight=45.0))
        decision = engine.decide(pred_batch.quality_mean, pred_batch.pred_cost_usd, pred_batch.pred_latency_ms)
        assert decision.chosen_model_idx.shape == (len(te_mat["query_ids"]),)

        # 8. Checkpoint saving
        ckpt_path = root / "smoke_router.pt"
        cfg_hash = compute_config_fingerprint(cfg)
        save_checkpoint(
            ckpt_path,
            router.state_dict(),
            model_class="JEPARouterModel",
            config_hash=cfg_hash,
            train_fingerprint=splits_p.pretrain.fingerprint,
            seed=0,
            git_revision=get_git_revision(),
        )
        assert ckpt_path.exists()

        # 9. Checkpoint loading
        rebuilt_backbone = JEPABackbone(
            num_models=len(seen_ids),
            query_dim=first.query_embedding.shape[0],
            response_dim=first.response_embedding.shape[0],
            latent_dim=cfg.encoder.latent_dim,
            hidden_dim=cfg.encoder.hidden_dim,
            meta_dim=meta_dim,
            model_emb_dim=cfg.encoder.model_emb_dim,
            predictor_type=cfg.jepa.predictor_type,
            probabilistic_mode=cfg.jepa.probabilistic_mode,
        )
        rebuilt_router = JEPARouterModel(rebuilt_backbone, head_hidden_dim=64, num_quality_heads=2)
        state, meta, _ = load_checkpoint(ckpt_path, expected_config_hash=cfg_hash)
        rebuilt_router.load_state_dict(state)
        assert meta.model_class == "JEPARouterModel"

        # 10. Prediction consistency
        rebuilt_pred = rebuilt_router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
        assert np.allclose(pred_batch.quality_mean, rebuilt_pred.quality_mean, atol=1e-6)
        assert np.allclose(pred_batch.pred_cost_usd, rebuilt_pred.pred_cost_usd, atol=1e-6)

        # 11. Benchmark metric calculation
        metrics = evaluate_router_predictions(
            pred_batch.quality_mean,
            te_mat["quality"],
            te_mat["cost_usd"],
            te_mat["latency_ms"],
            cost_hat=pred_batch.pred_cost_usd,
            latency_hat=pred_batch.pred_latency_ms,
        )
        assert np.isfinite(metrics["regret"]) and np.isfinite(metrics["mean_quality"])

        # 12. Report generation
        row = BenchmarkResult(
            experiment_name="smoke_test",
            method="jepa",
            dataset="balanced_general",
            seed=0,
            quality=metrics["mean_quality"],
            regret=metrics["regret"],
            cost=metrics["mean_cost_usd"],
            latency=metrics["mean_latency_ms"],
            selection_accuracy=metrics["top1_acc"],
            calibration_error=metrics["ece"],
            checkpoint_hash="smoke",
            config_hash=cfg_hash,
        )
        rep = ExperimentReport(
            experiment_name="smoke_test",
            hypothesis="Verify 12-step end-to-end smoke test pipeline.",
            config_hash=cfg_hash,
            git_revision=get_git_revision(),
            confirmatory=False,
            config=cfg.to_dict(),
            results=[row],
        )
        rep_path = root / "smoke_report.json"
        rep.save_json(rep_path)
        assert rep_path.exists()

        elapsed = time.perf_counter() - t0
        return {"passed": True, "elapsed_sec": float(elapsed), "metrics": metrics}
    finally:
        if tmp_obj is not None:
            tmp_obj.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 12-step JEPA-LLM-Router end-to-end smoke test.")
    parser.add_argument("--work-dir", type=str, default=None, help="Optional directory to keep artifacts.")
    args = parser.parse_args()
    summary = run_smoke_test(Path(args.work_dir) if args.work_dir else None)
    print(f"SMOKE TEST PASSED (12/12 steps) in {summary['elapsed_sec']:.2f}s | regret={summary['metrics']['regret']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
