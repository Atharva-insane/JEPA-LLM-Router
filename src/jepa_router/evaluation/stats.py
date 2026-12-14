"""Bootstrap confidence intervals and paired hypothesis tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Compute mean, std, and non-parametric percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires non-empty input.")
    if arr.size == 1:
        val = float(arr[0])
        return {"mean": val, "std": 0.0, "ci_low": val, "ci_high": val}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def paired_comparison(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired statistical comparison of (A - B) via bootstrap CI, t-test, and Wilcoxon."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of identical shape.")

    diff = a - b
    boot = bootstrap_ci(diff, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed)

    if np.allclose(diff, 0.0):
        t_p, w_p = 1.0, 1.0
    else:
        t_res = ttest_rel(a, b)
        t_p = float(t_res.pvalue) if not np.isnan(t_res.pvalue) else 1.0
        try:
            w_res = wilcoxon(a, b, zero_method="wilcox")
            w_p = float(w_res.pvalue)
        except Exception:
            w_p = 1.0

    return {
        "mean_diff": boot["mean"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "ttest_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
    }
