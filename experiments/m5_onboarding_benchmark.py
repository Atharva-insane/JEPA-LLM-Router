"""Milestone 5 experiment: zero-shot, unsupervised, and few-shot onboarding benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.data import DatasetPreprocessor, SyntheticWorldGenerator, create_splits  # noqa: E402
from jepa_router.losses import JEPAPretrainObjective  # noqa: E402
from jepa_router.models import JEPABackbone, JEPARouterModel, train_jepa_stage1, train_jepa_stage2  # noqa: E402
from jepa_router.onboarding import onboard_new_model  # noqa: E402
from jepa_router.utils import seed_everything  # noqa: E402

USD_LAMBDAS = (15.0, 45.0, 90.0)


def _meta_for_mat(ds_obj, qids: np.ndarray) -> np.ndarray:
    by_q = {
        r.query_id: r.metadata["pre_invocation_features"]
        for r in ds_obj.records
        if "pre_invocation_features" in r.metadata
    }
    return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)


def _fleet_regret(q_hat: np.ndarray, q_true: np.ndarray, cost_usd: np.ndarray) -> float:
    gaps = []
    idx = np.arange(len(q_true))
    for lam in USD_LAMBDAS:
        choice = (q_hat - lam * cost_usd).argmax(axis=1)
        util = q_true[idx, choice] - lam * cost_usd[idx, choice]
        oracle = (q_true - lam * cost_usd).max(axis=1)
        gaps.append(float((oracle - util).mean()))
    return float(np.mean(gaps))


def _eval_unseen(q_hat_all: np.ndarray, te_mat: dict) -> dict[str, float]:
    y_true_new = te_mat["quality"][:, -1]
    y_pred_new = q_hat_all[:, -1]
    rmse = float(np.sqrt(np.mean((y_true_new - y_pred_new) ** 2)))
    if float(np.std(y_pred_new)) < 1e-9:
        rho = 0.0
    else:
        rho = float(spearmanr(y_true_new, y_pred_new).statistic)
        if np.isnan(rho):
            rho = 0.0
    regret = _fleet_regret(q_hat_all, te_mat["quality"], te_mat["cost_usd"])
    return {"new_model_rmse": rmse, "new_model_spearman": rho, "fleet_regret": regret}


def run_benchmark(seeds: tuple[int, ...] = (0, 1)) -> dict[str, object]:
    results: dict[str, object] = {}
    k_values = [5, 20, 50, 120]

    for world_id in ("balanced_general", "specialist_ecosystem"):
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        unseen_id = gen.registry.unseen_model_ids[0]
        unseen_spec = gen.registry.get(unseen_id)
        all_ids = seen_ids + [unseen_id]

        raw_buckets: dict[str, list[dict[str, float]]] = {}

        for seed in seeds:
            seed_everything(seed)
            ds_seen = gen.generate(600, seed=100 + seed, include_unseen_models=False, label_rate=1.0)
            splits = create_splits(ds_seen, strategy="group", seed=seed)
            prep = DatasetPreprocessor().fit(splits.pretrain)
            pre_ds = prep.transform(splits.pretrain)
            sup_ds = prep.transform(splits.train_sup)

            onb_train_full = prep.transform(
                gen.generate(150, seed=700 + seed, only_models=[unseen_id], label_rate=1.0)
            )
            onb_train_unlab_full = prep.transform(
                gen.generate(150, seed=700 + seed, only_models=[unseen_id], label_rate=0.0)
            )
            onb_test = prep.transform(
                gen.generate(250, seed=800 + seed, include_unseen_models=True, label_rate=1.0)
            )
            te_mat = onb_test.to_query_matrix(all_ids)
            te_meta = _meta_for_mat(onb_test, te_mat["query_ids"])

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
            )
            obj = JEPAPretrainObjective(prediction_loss="mse", regularizer="vicreg", reg_weight=0.15)
            train_jepa_stage1(backbone, pre_ds, seen_ids, obj, epochs=10, batch_size=128, seed=seed)

            router = JEPARouterModel(backbone, head_hidden_dim=96, num_quality_heads=4)
            train_jepa_stage2(router, sup_ds, seen_ids, steps=300, batch_size=128, seed=seed)

            base_pred = router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)

            # Baseline 0: ignore unseen model
            ign = np.concatenate([base_pred.quality_mean, np.zeros((len(te_meta), 1), dtype=np.float32)], axis=1)
            raw_buckets.setdefault("ignore_new_model", []).append(_eval_unseen(ign, te_mat))

            # Mode 1: zero-shot metadata
            zs = onboard_new_model(router, unseen_spec, mode="zero_shot", adapter_type="embedding")
            zs_pred = zs.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
            raw_buckets.setdefault("zero_shot_metadata", []).append(_eval_unseen(zs_pred.quality_mean, te_mat))

            for k in k_values:
                sub_train = onb_train_full.subset(range(k), split_name="onboard_train")
                sub_arr = sub_train.to_long_arrays([unseen_id])

                # Mode 2: unsupervised (q, r) onboarding (0 quality labels)
                if k in (5, 20, 50):
                    sub_unlab = onb_train_unlab_full.subset(range(k), split_name="onboard_train")
                    for ad in ("embedding", "film"):
                        um = onboard_new_model(
                            router,
                            unseen_spec,
                            mode="unsupervised",
                            adapter_type=ad,  # type: ignore[arg-type]
                            onboard_train_ds=sub_unlab,
                            onboard_test_ds=onb_test,
                            steps=200,
                            seed=seed,
                        )
                        up = um.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
                        raw_buckets.setdefault(f"unsup_{ad}_k{k}", []).append(_eval_unseen(up.quality_mean, te_mat))

                # Mode 3: few-shot supervised across all 5 adapter types + kNN baseline
                for ad in ("embedding", "embedding_proj", "film", "lora", "supervised"):
                    fm = onboard_new_model(
                        router,
                        unseen_spec,
                        mode="few_shot",
                        adapter_type=ad,  # type: ignore[arg-type]
                        onboard_train_ds=sub_train,
                        onboard_test_ds=onb_test,
                        steps=220,
                        seed=seed,
                    )
                    fp = fm.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
                    raw_buckets.setdefault(f"fewshot_{ad}_k{k}", []).append(_eval_unseen(fp.quality_mean, te_mat))

                knn = KNeighborsRegressor(n_neighbors=min(5, k)).fit(sub_arr["query_emb"], sub_arr["quality"])
                knn_new = knn.predict(te_mat["query_emb"])[:, None].astype(np.float32)
                knn_all = np.concatenate([base_pred.quality_mean, knn_new], axis=1)
                raw_buckets.setdefault(f"fewshot_knn_k{k}", []).append(_eval_unseen(knn_all, te_mat))

        results[world_id] = {
            name: {
                m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))]
                for m in rows[0]
            }
            for name, rows in raw_buckets.items()
        }

    out_dir = REPO_ROOT / "artifacts" / "m5_onboarding"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "onboarding_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
