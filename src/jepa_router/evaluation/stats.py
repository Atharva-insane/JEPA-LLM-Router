"""Bootstrap confidence intervals, effect sizes, and multiple-comparison tests."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy.stats import rankdata, ttest_rel, wilcoxon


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


def cohens_d_paired(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute paired Cohen's d (mean(A - B) / std(A - B, ddof=1))."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    if diff.size <= 1:
        return 0.0
    sd = float(diff.std(ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(diff.mean() / sd)


def rank_biserial_paired(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> float:
    """Matched-pairs rank-biserial correlation across non-zero differences."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    total_rank = float(ranks.sum())
    if total_rank <= 0.0:
        return 0.0
    pos_rank = float(ranks[nonzero > 0].sum())
    neg_rank = float(ranks[nonzero < 0].sum())
    return float((pos_rank - neg_rank) / total_rank)


def adjust_pvalues(
    pvalues: Sequence[float] | np.ndarray,
    method: Literal["holm", "bh", "none"] = "holm",
) -> np.ndarray:
    """Apply Holm-Bonferroni or Benjamini-Hochberg FDR multiple-comparison correction."""
    p = np.asarray(pvalues, dtype=np.float64)
    n = p.size
    if n == 0 or method == "none":
        return p.copy()
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = np.empty_like(sorted_p)
    if method == "holm":
        running_max = 0.0
        for i, val in enumerate(sorted_p):
            cand = min(1.0, float(val) * (n - i))
            running_max = max(running_max, cand)
            adjusted_sorted[i] = running_max
    elif method == "bh":
        running_min = 1.0
        for i in range(n - 1, -1, -1):
            cand = min(1.0, float(sorted_p[i]) * n / (i + 1))
            running_min = min(running_min, cand)
            adjusted_sorted[i] = running_min
    else:
        raise ValueError(f"Unknown p-value correction method {method!r}")
    out = np.empty_like(p)
    out[order] = adjusted_sorted
    return out


def paired_comparison(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired statistical comparison of (A - B) via bootstrap CI, t-test, Wilcoxon, and effect sizes."""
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
        "cohens_d": cohens_d_paired(a, b),
        "rank_biserial": rank_biserial_paired(a, b),
        "n_pairs": float(a.size),
    }


def compare_multiple_methods(
    method_scores: dict[str, np.ndarray | Sequence[float]],
    reference_method: str,
    *,
    correction: Literal["holm", "bh", "none"] = "holm",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Run paired comparisons of `reference_method - other` with multiple-comparison correction."""
    if reference_method not in method_scores:
        raise KeyError(f"Reference method {reference_method!r} missing from method_scores.")
    ref = np.asarray(method_scores[reference_method], dtype=np.float64)
    others = [m for m in method_scores if m != reference_method]
    raw: dict[str, dict[str, float]] = {}
    t_pvals: list[float] = []
    w_pvals: list[float] = []
    for name in others:
        res = paired_comparison(
            ref,
            method_scores[name],
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
        raw[name] = res
        t_pvals.append(res["ttest_pvalue"])
        w_pvals.append(res["wilcoxon_pvalue"])

    t_adj = adjust_pvalues(t_pvals, method=correction)
    w_adj = adjust_pvalues(w_pvals, method=correction)
    for i, name in enumerate(others):
        raw[name]["ttest_pvalue_adj"] = float(t_adj[i])
        raw[name]["wilcoxon_pvalue_adj"] = float(w_adj[i])
        raw[name]["correction_method"] = correction
    return raw
