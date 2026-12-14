"""Milestone 3 diagnostic experiment: Stage-1 JEPA ablations on non-leaked multi-world data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.data import (  # noqa: E402
    TASKS,
    DatasetPreprocessor,
    SyntheticWorldGenerator,
    create_splits,
)
from jepa_router.losses import (  # noqa: E402
    JEPAPretrainObjective,
    compute_representation_diagnostics,
    evaluate_linear_probes,
)
from jepa_router.models import JEPABackbone, extract_query_meta_tensor, train_jepa_stage1  # noqa: E402
from jepa_router.utils import seed_everything  # noqa: E402


def _eval_stage1(
    model: JEPABackbone,
    train_sup,
    test_ds,
    seen_ids: list[str],
) -> dict[str, float]:
    model.eval()
    tr_arr = train_sup.to_long_arrays(seen_ids)
    te_arr = test_ds.to_long_arrays(seen_ids)
    tr_mat = train_sup.to_query_matrix(seen_ids)
    te_mat = test_ds.to_query_matrix(seen_ids)

    task_to_idx = {t: i for i, t in enumerate(TASKS)}
    y_tr_task = np.array([task_to_idx[t] for t in tr_mat["tasks"]])
    y_te_task = np.array([task_to_idx[t] for t in te_mat["tasks"]])

    with torch.no_grad():
        q_tr = torch.from_numpy(tr_arr["query_emb"]).float()
        m_tr = torch.from_numpy(tr_arr["model_idx"]).long()
        meta_tr = extract_query_meta_tensor(train_sup)
        sx_tr, pred_tr = model.predict_latent(q_tr, m_tr, query_meta=meta_tr)

        q_te = torch.from_numpy(te_arr["query_emb"]).float()
        m_te = torch.from_numpy(te_arr["model_idx"]).long()
        r_te = torch.from_numpy(te_arr["response_emb"]).float()
        meta_te = extract_query_meta_tensor(test_ds)
        sx_te, pred_te, sy_te = model.forward_pretrain(q_te, m_te, r_te, query_meta=meta_te)

        # Query-level context representations for task/difficulty probes (pass aligned query_meta!)
        def _query_meta_for_matrix(ds_obj, qids):
            by_qid = {}
            for rec in ds_obj.records:
                if rec.query_id not in by_qid and "pre_invocation_features" in rec.metadata:
                    by_qid[rec.query_id] = rec.metadata["pre_invocation_features"]
            if len(by_qid) != len(qids):
                return None
            return torch.from_numpy(np.stack([by_qid[str(q)] for q in qids], axis=0).astype(np.float32))

        meta_q_tr = _query_meta_for_matrix(train_sup, tr_mat["query_ids"])
        meta_q_te = _query_meta_for_matrix(test_ds, te_mat["query_ids"])
        sx_q_tr = model.encode_context(torch.from_numpy(tr_mat["query_emb"]).float(), query_meta=meta_q_tr).numpy()
        sx_q_te = model.encode_context(torch.from_numpy(te_mat["query_emb"]).float(), query_meta=meta_q_te).numpy()

        latent_mse = float(torch.nn.functional.mse_loss(pred_te.mean, sy_te).item())

    diag = compute_representation_diagnostics(sx_te)
    query_probes = evaluate_linear_probes(
        sx_q_tr,
        sx_q_te,
        task_train=y_tr_task,
        task_test=y_te_task,
        difficulty_train=tr_mat["difficulty"],
        difficulty_test=te_mat["difficulty"],
    )
    pair_feat_tr = np.concatenate([sx_tr.numpy(), pred_tr.mean.numpy()], axis=-1)
    pair_feat_te = np.concatenate([sx_te.numpy(), pred_te.mean.numpy()], axis=-1)
    quality_probes = evaluate_linear_probes(
        pair_feat_tr,
        pair_feat_te,
        quality_train=tr_arr["quality"],
        quality_test=te_arr["quality"],
    )
    return {
        "test_latent_mse": latent_mse,
        **diag,
        **query_probes,
        **quality_probes,
    }


def run_ablations(seeds: tuple[int, ...] = (0, 1)) -> dict[str, object]:
    configs = [
        {"name": "reg_none", "reg": "none", "pred": "film", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "reg_vicreg", "reg": "vicreg", "pred": "film", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "reg_sigreg", "reg": "sigreg", "pred": "film", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "reg_both", "reg": "both", "pred": "film", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "pred_concat", "reg": "vicreg", "pred": "concat_mlp", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "pred_transformer", "reg": "vicreg", "pred": "transformer", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "repr_id", "reg": "vicreg", "pred": "film", "repr": "id", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "repr_metadata", "reg": "vicreg", "pred": "film", "repr": "metadata", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "repr_behavioural", "reg": "vicreg", "pred": "film", "repr": "behavioural", "prob": "deterministic", "loss": "mse", "ema": True},
        {"name": "prob_gaussian", "reg": "vicreg", "pred": "film", "repr": "hybrid", "prob": "gaussian", "loss": "nll", "ema": True},
        {"name": "prob_mixture", "reg": "vicreg", "pred": "film", "repr": "hybrid", "prob": "mixture", "loss": "nll", "ema": True},
        {"name": "no_ema", "reg": "vicreg", "pred": "film", "repr": "hybrid", "prob": "deterministic", "loss": "mse", "ema": False},
    ]

    results: dict[str, dict[str, object]] = {}
    for world_id in ("balanced_general", "multimodal_shifted"):
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        world_res: dict[str, object] = {}

        for cfg in configs:
            per_seed = []
            for seed in seeds:
                seed_everything(seed)
                ds = gen.generate(700, seed=100 + seed, label_rate=1.0)
                splits = create_splits(ds, strategy="group", seed=seed)
                prep = DatasetPreprocessor().fit(splits.pretrain)
                pre_ds = prep.transform(splits.pretrain)
                sup_ds = prep.transform(splits.train_sup)
                te_ds = prep.transform(splits.test)

                model = JEPABackbone(
                    num_models=len(seen_ids),
                    query_dim=gen.spec.d_query,
                    response_dim=gen.spec.d_resp,
                    latent_dim=64,
                    hidden_dim=128,
                    meta_dim=4,
                    model_emb_dim=24,
                    model_repr_type=cfg["repr"],  # type: ignore[arg-type]
                    predictor_type=cfg["pred"],   # type: ignore[arg-type]
                    probabilistic_mode=cfg["prob"],  # type: ignore[arg-type]
                )
                obj = JEPAPretrainObjective(
                    prediction_loss=cfg["loss"],  # type: ignore[arg-type]
                    regularizer=cfg["reg"],       # type: ignore[arg-type]
                    reg_weight=0.15,
                )
                train_jepa_stage1(
                    model,
                    pre_ds,
                    seen_ids,
                    obj,
                    epochs=12,
                    batch_size=128,
                    use_ema=bool(cfg["ema"]),
                    seed=seed,
                )
                metrics = _eval_stage1(model, sup_ds, te_ds, seen_ids)
                per_seed.append(metrics)

            agg = {
                k: [
                    float(np.mean([r[k] for r in per_seed])),
                    float(np.std([r[k] for r in per_seed])),
                ]
                for k in per_seed[0]
            }
            world_res[str(cfg["name"])] = agg
        results[world_id] = world_res

    out_dir = REPO_ROOT / "artifacts" / "m3_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_ablations.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_ablations()
    print(json.dumps(out, indent=2))
