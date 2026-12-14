"""Milestone 1 diagnostic experiment: quantitative audit of legacy/data.py quality injection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "legacy"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import data as legacy_data  # noqa: E402
from jepa_router.config import ProjectConfig  # noqa: E402
from jepa_router.utils import ExperimentTracker, compute_config_fingerprint, seed_everything  # noqa: E402


def effective_rank(x: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def run_audit(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, object]:
    cfg = ProjectConfig(experiment_name="m1_legacy_audit")
    cfg.validate()
    tracker = ExperimentTracker(
        REPO_ROOT / "artifacts" / "m1_audit",
        cfg.experiment_name,
        compute_config_fingerprint(cfg),
    )

    per_seed = []
    for seed in seeds:
        seed_everything(seed, deterministic_torch=False)
        world = legacy_data.World(seed=0)
        tr_raw = legacy_data.generate(world, 2000, 100 + seed)
        te_raw = legacy_data.generate(world, 2000, 200 + seed)
        tr, te = legacy_data.standardize(tr_raw, te_raw)

        # Counterfactual response embedding without the 2.0 * (Q - 0.5) * q_dir injection term
        rng_tr = np.random.default_rng(100 + seed)
        rng_te = np.random.default_rng(200 + seed)
        # Reconstruct pure task + model + noise response without direct Q injection
        r_no_q_tr = (
            0.8 * world.task_resp[tr["task"]][:, None, :]
            + 0.5 * world.model_resp[None]
            + 0.3 * rng_tr.normal(size=tr["R"].shape)
        ).astype(np.float32)
        r_no_q_te = (
            0.8 * world.task_resp[te["task"]][:, None, :]
            + 0.5 * world.model_resp[None]
            + 0.3 * rng_te.normal(size=te["R"].shape)
        ).astype(np.float32)
        rm = r_no_q_tr.reshape(-1, legacy_data.D_R).mean(0)
        rs = r_no_q_tr.reshape(-1, legacy_data.D_R).std(0) + 1e-6
        r_no_q_tr = (r_no_q_tr - rm) / rs
        r_no_q_te = (r_no_q_te - rm) / rs

        # Probe 1: Linear Ridge from R_m -> Q_m (across seen models 0..2)
        r2_r_to_q = []
        r2_q_to_q = []
        r2_r_no_q_to_q = []
        for m in range(3):
            reg_r = Ridge(alpha=1.0).fit(tr["R"][:, m], tr["Q"][:, m])
            r2_r_to_q.append(float(r2_score(te["Q"][:, m], reg_r.predict(te["R"][:, m]))))

            reg_q = Ridge(alpha=1.0).fit(tr["q"], tr["Q"][:, m])
            r2_q_to_q.append(float(r2_score(te["Q"][:, m], reg_q.predict(te["q"]))))

            reg_rnq = Ridge(alpha=1.0).fit(r_no_q_tr[:, m], tr["Q"][:, m])
            r2_r_no_q_to_q.append(float(r2_score(te["Q"][:, m], reg_rnq.predict(r_no_q_te[:, m]))))

        row = {
            "seed": seed,
            "r2_legacy_R_to_Q_mean": float(np.mean(r2_r_to_q)),
            "r2_legacy_R_to_Q_per_model": r2_r_to_q,
            "r2_legacy_q_to_Q_mean": float(np.mean(r2_q_to_q)),
            "r2_no_leak_R_to_Q_mean": float(np.mean(r2_r_no_q_to_q)),
            "q_eff_rank": effective_rank(tr["q"]),
            "R_eff_rank": effective_rank(tr["R"].reshape(-1, legacy_data.D_R)),
        }
        per_seed.append(row)
        tracker.log_metrics("legacy_audit", seed, row)

    summary = {
        "n_seeds": len(seeds),
        "r2_legacy_R_to_Q_mean": [
            float(np.mean([r["r2_legacy_R_to_Q_mean"] for r in per_seed])),
            float(np.std([r["r2_legacy_R_to_Q_mean"] for r in per_seed])),
        ],
        "r2_legacy_q_to_Q_mean": [
            float(np.mean([r["r2_legacy_q_to_Q_mean"] for r in per_seed])),
            float(np.std([r["r2_legacy_q_to_Q_mean"] for r in per_seed])),
        ],
        "r2_no_leak_R_to_Q_mean": [
            float(np.mean([r["r2_no_leak_R_to_Q_mean"] for r in per_seed])),
            float(np.std([r["r2_no_leak_R_to_Q_mean"] for r in per_seed])),
        ],
        "q_eff_rank_mean": float(np.mean([r["q_eff_rank"] for r in per_seed])),
        "R_eff_rank_mean": float(np.mean([r["R_eff_rank"] for r in per_seed])),
        "per_seed": per_seed,
    }
    out_path = REPO_ROOT / "artifacts" / "m1_audit" / "audit_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_audit()
    print(json.dumps(result, indent=2))
