"""Milestone 4 diagnostic experiment: decomposed uncertainty vs legacy error & calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits  # noqa: E402
from jepa_router.losses import JEPAPretrainObjective  # noqa: E402
from jepa_router.models import (  # noqa: E402
    JEPABackbone,
    JEPARouterModel,
    train_jepa_stage1,
    train_jepa_stage2,
)
from jepa_router.uncertainty import (  # noqa: E402
    FailureRiskCalibrator,
    SplitConformalCalibrator,
    UncertaintyDecomposer,
    brier_score,
    conformal_coverage_and_width,
    expected_calibration_error,
    ood_detection_metrics,
    selective_risk_coverage_aurc,
)
from jepa_router.utils import seed_everything  # noqa: E402


def _meta_for_mat(ds_obj, qids: np.ndarray) -> np.ndarray:
    by_q = {
        r.query_id: r.metadata["pre_invocation_features"]
        for r in ds_obj.records
        if "pre_invocation_features" in r.metadata
    }
    return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)


def _fit_legacy_energy_head(backbone: JEPABackbone, pre_ds, seen_ids: list[str], seed: int) -> nn.Module:
    """Reproduce legacy Stage-1b energy head predicting log(||sy_hat - sy||^2) from (sx, e_m)."""
    backbone.eval()
    arr = pre_ds.to_long_arrays(seen_ids)
    q_t = torch.from_numpy(arr["query_emb"]).float()
    m_t = torch.from_numpy(arr["model_idx"]).long()
    r_t = torch.from_numpy(arr["response_emb"]).float()
    meta_t = torch.from_numpy(
        np.stack([r.metadata["pre_invocation_features"] for r in pre_ds.records], axis=0).astype(np.float32)
    )
    with torch.no_grad():
        sx, pred, sy = backbone.forward_pretrain(q_t, m_t, r_t, query_meta=meta_t)
        em = backbone.model_encoder(m_t)
        err = ((pred.mean - sy) ** 2).mean(dim=-1)
        target = torch.log(err + 1e-6)
        feats = torch.cat([sx, em], dim=-1)

    head = nn.Sequential(
        nn.Linear(feats.shape[-1], 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)
    for _ in range(250):
        idx = rng.integers(0, len(feats), size=min(256, len(feats)))
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(head(feats[idx]).squeeze(-1), target[idx])
        loss.backward()
        opt.step()
    return head


def _predict_legacy_energy(backbone: JEPABackbone, head: nn.Module, q_mat: np.ndarray, meta_mat: np.ndarray, n_models: int) -> np.ndarray:
    backbone.eval()
    head.eval()
    q_t = torch.from_numpy(q_mat).float()
    meta_t = torch.from_numpy(meta_mat).float()
    out = np.zeros((len(q_mat), n_models), dtype=np.float32)
    with torch.no_grad():
        sx = backbone.encode_context(q_t, query_meta=meta_t)
        for m in range(n_models):
            em = backbone.model_encoder(torch.full((len(q_mat),), m, dtype=torch.long))
            out[:, m] = head(torch.cat([sx, em], dim=-1)).squeeze(-1).numpy()
    return out


def run_experiment(seeds: tuple[int, ...] = (0, 1)) -> dict[str, object]:
    results: dict[str, object] = {}
    for world_id in ("balanced_general", "multimodal_shifted"):
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        per_seed = []

        for seed in seeds:
            seed_everything(seed)
            ds = gen.generate(700, seed=100 + seed, label_rate=1.0)
            splits = create_splits(ds, strategy="group", seed=seed)
            prep = DatasetPreprocessor().fit(splits.pretrain)
            pre_ds = prep.transform(splits.pretrain)
            sup_ds = prep.transform(splits.train_sup)
            cal_ds = prep.transform(splits.cal)
            te_ds = prep.transform(splits.test)
            ood_ds = prep.transform(gen.generate(150, seed=500 + seed, regime="ood_shift"))

            backbone = JEPABackbone(
                num_models=len(seen_ids),
                query_dim=gen.spec.d_query,
                response_dim=gen.spec.d_resp,
                latent_dim=64,
                hidden_dim=128,
                meta_dim=4,
                model_emb_dim=24,
                model_repr_type="hybrid",
                predictor_type="film",
                probabilistic_mode="ensemble",
                ensemble_size=4,
            )
            obj = JEPAPretrainObjective(prediction_loss="nll", regularizer="vicreg", reg_weight=0.15)
            train_jepa_stage1(backbone, pre_ds, seen_ids, obj, epochs=10, batch_size=128, seed=seed)

            router = JEPARouterModel(backbone, head_hidden_dim=96, num_quality_heads=4)
            train_jepa_stage2(router, sup_ds, seen_ids, steps=350, batch_size=128, seed=seed)
            legacy_eh = _fit_legacy_energy_head(backbone, pre_ds, seen_ids, seed=seed)

            sup_mat = sup_ds.to_query_matrix(seen_ids)
            cal_mat = cal_ds.to_query_matrix(seen_ids)
            te_mat = te_ds.to_query_matrix(seen_ids)
            ood_mat = ood_ds.to_query_matrix(seen_ids)

            sup_meta = _meta_for_mat(sup_ds, sup_mat["query_ids"])
            cal_meta = _meta_for_mat(cal_ds, cal_mat["query_ids"])
            te_meta = _meta_for_mat(te_ds, te_mat["query_ids"])
            ood_meta = _meta_for_mat(ood_ds, ood_mat["query_ids"])

            sup_pred = router.predict_all_models(sup_mat["query_emb"], query_meta=sup_meta)
            cal_pred = router.predict_all_models(cal_mat["query_emb"], query_meta=cal_meta)
            te_pred = router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
            ood_pred = router.predict_all_models(ood_mat["query_emb"], query_meta=ood_meta)

            pre_mat = pre_ds.to_query_matrix(seen_ids)
            pre_meta = _meta_for_mat(pre_ds, pre_mat["query_ids"])
            pre_pred = router.predict_all_models(pre_mat["query_emb"], query_meta=pre_meta)

            decomp = UncertaintyDecomposer(ood_method="hybrid").fit_ood(
                pre_pred.sx, query_emb_train=pre_mat["query_emb"], split_name="pretrain"
            )
            cal_unc = decomp.decompose(cal_pred, query_emb=cal_mat["query_emb"])
            te_unc = decomp.decompose(te_pred, query_emb=te_mat["query_emb"])
            ood_unc = decomp.decompose(ood_pred, query_emb=ood_mat["query_emb"])

            conformal = SplitConformalCalibrator(alpha=0.10).fit(
                cal_mat["quality"], cal_pred.quality_mean, cal_unc.total_std, split_name="cal"
            )
            fail_cal = FailureRiskCalibrator(failure_threshold=0.15).fit(
                cal_mat["quality"], cal_pred.quality_mean, cal_unc, split_name="cal"
            )
            te_ann = fail_cal.annotate(te_pred.quality_mean, te_unc, conformal=conformal)
            ood_ann = fail_cal.annotate(ood_pred.quality_mean, ood_unc, conformal=conformal)

            # Legacy energy signals for comparison
            te_energy = _predict_legacy_energy(backbone, legacy_eh, te_mat["query_emb"], te_meta, len(seen_ids))
            ood_energy = _predict_legacy_energy(backbone, legacy_eh, ood_mat["query_emb"], ood_meta, len(seen_ids))

            # Metrics on IID test
            cov_iid = conformal_coverage_and_width(te_mat["quality"], te_ann.quality_lcb, te_ann.quality_ucb)
            abs_err_iid = np.abs(te_mat["quality"] - te_pred.quality_mean)
            fail_iid = (abs_err_iid > 0.15).astype(int).ravel()
            top1_acc = float((te_pred.quality_mean.argmax(1) == te_mat["quality"].argmax(1)).mean())

            # OOD separation (IID test vs OOD shift)
            ood_hybrid = ood_detection_metrics(te_unc.ood_query, ood_unc.ood_query)
            ood_maha = ood_detection_metrics(decomp.maha.score(te_pred.sx), decomp.maha.score(ood_pred.sx))
            ood_knn = ood_detection_metrics(decomp.knn.score(te_pred.sx), decomp.knn.score(ood_pred.sx))
            ood_epi = ood_detection_metrics(te_unc.epistemic.mean(1), ood_unc.epistemic.mean(1))
            ood_leg = ood_detection_metrics(te_energy.mean(1), ood_energy.mean(1))

            # Selective risk AURC across IID + OOD combined test pool
            comb_err = np.concatenate([abs_err_iid.ravel(), np.abs(ood_mat["quality"] - ood_pred.quality_mean).ravel()])
            comb_fail = (comb_err > 0.15).astype(int)
            aurc_rand = float(comb_err.mean())
            aurc_leg = selective_risk_coverage_aurc(comb_err, np.concatenate([te_energy.ravel(), ood_energy.ravel()]))
            aurc_epi = selective_risk_coverage_aurc(comb_err, np.concatenate([te_unc.epistemic.ravel(), ood_unc.epistemic.ravel()]))
            aurc_cal = selective_risk_coverage_aurc(
                comb_err, np.concatenate([te_ann.failure_prob.ravel(), ood_ann.failure_prob.ravel()])
            )

            fail_auroc_leg = float(roc_auc_score(comb_fail, np.concatenate([te_energy.ravel(), ood_energy.ravel()])))
            fail_auroc_cal = float(
                roc_auc_score(comb_fail, np.concatenate([te_ann.failure_prob.ravel(), ood_ann.failure_prob.ravel()]))
            )

            per_seed.append(
                {
                    "iid_rmse": float(np.sqrt(np.mean((te_mat["quality"] - te_pred.quality_mean) ** 2))),
                    "iid_ece": expected_calibration_error(te_mat["quality"], te_pred.quality_mean),
                    "iid_brier": brier_score(te_mat["quality"], te_pred.quality_mean),
                    "iid_top1_acc": top1_acc,
                    "conformal_coverage": cov_iid["coverage"],
                    "conformal_width": cov_iid["mean_width"],
                    "ood_auroc_hybrid": ood_hybrid["auroc"],
                    "ood_auroc_mahalanobis_sx": ood_maha["auroc"],
                    "ood_auroc_knn_sx": ood_knn["auroc"],
                    "ood_auroc_epistemic": ood_epi["auroc"],
                    "ood_auroc_legacy_energy": ood_leg["auroc"],
                    "fail_auroc_legacy_energy": fail_auroc_leg,
                    "fail_auroc_calibrated_risk": fail_auroc_cal,
                    "aurc_random": aurc_rand,
                    "aurc_legacy_energy": aurc_leg,
                    "aurc_epistemic": aurc_epi,
                    "aurc_calibrated_risk": aurc_cal,
                }
            )

        results[world_id] = {
            k: [float(np.mean([r[k] for r in per_seed])), float(np.std([r[k] for r in per_seed]))]
            for k in per_seed[0]
        }

    out_dir = REPO_ROOT / "artifacts" / "m4_uncertainty"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "uncertainty_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
