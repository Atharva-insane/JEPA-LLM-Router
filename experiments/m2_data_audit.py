"""Milestone 2 diagnostic experiment: audit multi-world synthetic data & anti-leakage guarantees."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.data import (  # noqa: E402
    TASKS,
    WORLD_SPECS,
    DatasetPreprocessor,
    SyntheticWorldGenerator,
    assert_no_leakage,
    create_splits,
)
from jepa_router.utils import seed_everything  # noqa: E402


def audit_worlds(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, object]:
    summary: dict[str, object] = {}

    for world_id in WORLD_SPECS:
        gen = SyntheticWorldGenerator(world_id)
        per_seed = []

        for seed in seeds:
            seed_everything(seed, deterministic_torch=False)
            ds = gen.generate(600, seed=100 + seed, label_rate=1.0)
            splits = create_splits(ds, strategy="temporal", seed=seed)
            assert_no_leakage(
                {
                    "pretrain": splits.pretrain,
                    "train_sup": splits.train_sup,
                    "val": splits.val,
                    "cal": splits.cal,
                    "test": splits.test,
                },
                require_temporal_order=True,
            )

            prep = DatasetPreprocessor().fit(splits.pretrain)
            tr_sup = prep.transform(splits.train_sup)
            te = prep.transform(splits.test)

            tr_mat = tr_sup.to_query_matrix(gen.registry.seen_model_ids)
            te_mat = te.to_query_matrix(gen.registry.seen_model_ids)

            # Check 1: Does R linearly leak Q globally? (Should be modest, task-driven, NOT 0.8+ shortcut)
            r_to_q_r2 = []
            q_to_q_r2 = []
            for m in range(len(gen.registry.seen_model_ids)):
                reg_r = Ridge(alpha=5.0).fit(tr_mat["response_emb"][:, m], tr_mat["quality"][:, m])
                r_to_q_r2.append(float(r2_score(te_mat["quality"][:, m], reg_r.predict(te_mat["response_emb"][:, m]))))

                reg_q = Ridge(alpha=5.0).fit(tr_mat["query_emb"], tr_mat["quality"][:, m])
                q_to_q_r2.append(float(r2_score(te_mat["quality"][:, m], reg_q.predict(te_mat["query_emb"]))))

            # Check 2: Task separability in query and response spaces
            task_to_idx = {t: i for i, t in enumerate(TASKS)}
            y_tr_task = np.array([task_to_idx[t] for t in tr_mat["tasks"]])
            y_te_task = np.array([task_to_idx[t] for t in te_mat["tasks"]])
            clf_q = LogisticRegression(max_iter=500).fit(tr_mat["query_emb"], y_tr_task)
            task_acc_q = float(accuracy_score(y_te_task, clf_q.predict(te_mat["query_emb"])))

            # Check 3: Response mode separability in R (multi-modality verification)
            tr_long = tr_sup.to_long_arrays(gen.registry.seen_model_ids)
            te_long = te.to_long_arrays(gen.registry.seen_model_ids)
            modes_tr = np.array([r.metadata["response_mode"] for r in tr_sup.records])
            modes_te = np.array([r.metadata["response_mode"] for r in te.records])
            clf_mode = LogisticRegression(max_iter=500).fit(tr_long["response_emb"], modes_tr)
            mode_acc_r = float(accuracy_score(modes_te, clf_mode.predict(te_long["response_emb"])))

            per_seed.append(
                {
                    "seed": seed,
                    "r_to_q_r2_mean": float(np.mean(r_to_q_r2)),
                    "q_to_q_r2_mean": float(np.mean(q_to_q_r2)),
                    "task_acc_from_q": task_acc_q,
                    "mode_acc_from_r": mode_acc_r,
                    "mean_cost_usd": float(te_long["cost_usd"].mean()),
                    "min_cost_usd": float(te_long["cost_usd"].min()),
                    "max_cost_usd": float(te_long["cost_usd"].max()),
                    "mean_latency_ms": float(te_long["latency_ms"].mean()),
                }
            )

        summary[world_id] = {
            "r_to_q_r2_mean": [
                float(np.mean([x["r_to_q_r2_mean"] for x in per_seed])),
                float(np.std([x["r_to_q_r2_mean"] for x in per_seed])),
            ],
            "q_to_q_r2_mean": [
                float(np.mean([x["q_to_q_r2_mean"] for x in per_seed])),
                float(np.std([x["q_to_q_r2_mean"] for x in per_seed])),
            ],
            "task_acc_from_q": float(np.mean([x["task_acc_from_q"] for x in per_seed])),
            "mode_acc_from_r": float(np.mean([x["mode_acc_from_r"] for x in per_seed])),
            "mean_cost_usd": float(np.mean([x["mean_cost_usd"] for x in per_seed])),
            "cost_range_usd": [
                float(np.min([x["min_cost_usd"] for x in per_seed])),
                float(np.max([x["max_cost_usd"] for x in per_seed])),
            ],
            "mean_latency_ms": float(np.mean([x["mean_latency_ms"] for x in per_seed])),
        }

    out_dir = REPO_ROOT / "artifacts" / "m2_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(audit_worlds(), indent=2))
