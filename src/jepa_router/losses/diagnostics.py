"""Representation collapse monitors and downstream semantic probe diagnostics."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, r2_score


@torch.no_grad()
def compute_representation_diagnostics(z: torch.Tensor | np.ndarray, eps: float = 1e-8) -> dict[str, float]:
    """Compute variance, covariance, effective rank, isotropy, and norm statistics."""
    arr = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    arr = arr.astype(np.float64)
    if arr.shape[0] < 2:
        return {
            "mean_std": 0.0,
            "min_std": 0.0,
            "offdiag_cov_rms": 0.0,
            "effective_rank": 1.0,
            "isotropy_sv_ratio": 0.0,
            "mean_norm": float(np.linalg.norm(arr, axis=-1).mean()),
            "std_norm": 0.0,
        }

    norms = np.linalg.norm(arr, axis=-1)
    zc = arr - arr.mean(axis=0, keepdims=True)
    stds = zc.std(axis=0)
    cov = (zc.T @ zc) / max(1, arr.shape[0] - 1)
    off = cov - np.diag(np.diag(cov))
    off_rms = float(np.sqrt((off ** 2).sum() / max(1, arr.shape[1] * (arr.shape[1] - 1))))

    svals = np.linalg.svd(zc, compute_uv=False)
    p = svals / max(float(svals.sum()), eps)
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    isotropy_sv_ratio = float(svals.min() / max(float(svals.max()), eps))

    return {
        "mean_std": float(stds.mean()),
        "min_std": float(stds.min()),
        "offdiag_cov_rms": off_rms,
        "effective_rank": eff_rank,
        "isotropy_sv_ratio": isotropy_sv_ratio,
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
    }


def evaluate_linear_probes(
    z_train: np.ndarray,
    z_test: np.ndarray,
    *,
    task_train: np.ndarray | None = None,
    task_test: np.ndarray | None = None,
    difficulty_train: np.ndarray | None = None,
    difficulty_test: np.ndarray | None = None,
    quality_train: np.ndarray | None = None,
    quality_test: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure semantic usefulness of frozen latents via linear probes on held-out targets."""
    metrics: dict[str, float] = {}

    if task_train is not None and task_test is not None and len(np.unique(task_train)) > 1:
        clf = LogisticRegression(max_iter=500).fit(z_train, task_train)
        metrics["probe_task_acc"] = float(accuracy_score(task_test, clf.predict(z_test)))

    if difficulty_train is not None and difficulty_test is not None:
        valid_tr = ~np.isnan(difficulty_train)
        valid_te = ~np.isnan(difficulty_test)
        if valid_tr.sum() > 5 and valid_te.sum() > 5:
            reg = RidgeCV(alphas=(0.1, 1.0, 10.0, 50.0, 200.0)).fit(z_train[valid_tr], difficulty_train[valid_tr])
            metrics["probe_difficulty_r2"] = float(
                r2_score(difficulty_test[valid_te], reg.predict(z_test[valid_te]))
            )

    if quality_train is not None and quality_test is not None:
        valid_tr = ~np.isnan(quality_train)
        valid_te = ~np.isnan(quality_test)
        if valid_tr.sum() > 5 and valid_te.sum() > 5:
            reg_q = RidgeCV(alphas=(0.1, 1.0, 10.0, 50.0, 200.0)).fit(z_train[valid_tr], quality_train[valid_tr])
            metrics["probe_quality_r2"] = float(
                r2_score(quality_test[valid_te], reg_q.predict(z_test[valid_te]))
            )

    return metrics
