"""Official LLMRouterBench Performance-Oriented and Performance-Cost metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def evaluate_performance_oriented(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    *,
    random_acc: float,
    best_single_acc: float,
    oracle_acc: float,
) -> dict[str, Any]:
    """Compute AvgAcc, Gain@R, Gain@B, Gap@O, and per-query accuracies."""
    chosen = np.argmax(q_hat, axis=1)
    idx = np.arange(len(q_true))
    per_query_acc = q_true[idx, chosen].astype(np.float64)
    avg_acc = float(np.nanmean(per_query_acc))
    gain_r_abs = float(avg_acc - random_acc)
    gain_r_rel = float(gain_r_abs / max(random_acc, 1e-8))
    gain_b_abs = float(avg_acc - best_single_acc)
    gain_b_rel = float(gain_b_abs / max(best_single_acc, 1e-8))
    gap_o = float(oracle_acc - avg_acc)
    return {
        "avg_acc": avg_acc,
        "gain_r_abs": gain_r_abs,
        "gain_r_rel": gain_r_rel,
        "gain_b_abs": gain_b_abs,
        "gain_b_rel": gain_b_rel,
        "gap_o": gap_o,
        "per_query_acc": per_query_acc,
        "chosen": chosen,
    }


def _extract_pareto_nondominated(points: np.ndarray) -> np.ndarray:
    """Return subset of (cost, acc) sorted by cost where acc strictly increases."""
    order = np.argsort(points[:, 0])
    sorted_pts = points[order]
    front: list[np.ndarray] = []
    best_acc = -1.0
    for pt in sorted_pts:
        if pt[1] > best_acc + 1e-9:
            front.append(pt)
            best_acc = float(pt[1])
    return np.asarray(front, dtype=np.float64)


def compute_pareto_distance(
    router_curve: np.ndarray,
    global_frontier: np.ndarray,
    *,
    max_cost: float,
) -> float:
    """Mean normalized Euclidean distance from router curve to empirical Pareto frontier."""
    if len(router_curve) == 0 or len(global_frontier) == 0:
        return float("nan")
    mc = max(max_cost, 1e-9)
    rc_norm = np.column_stack([router_curve[:, 0] / mc, 1.0 - router_curve[:, 1]])
    gf_norm = np.column_stack([global_frontier[:, 0] / mc, 1.0 - global_frontier[:, 1]])
    dists = np.linalg.norm(rc_norm[:, None, :] - gf_norm[None, :, :], axis=-1).min(axis=1)
    return float(np.mean(dists))


def evaluate_performance_cost_frontier(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    cost_hat: np.ndarray,
    cost_usd: np.ndarray,
    *,
    best_single_acc: float,
    best_single_cost: float,
    lambdas: Sequence[float] | None = None,
    custom_scores_fn: Any | None = None,
) -> dict[str, Any]:
    """Trace Performance-Cost curve using ONLY pre-invocation predicted costs."""
    if lambdas is None:
        # Spans wide USD sensitivities appropriate for LLMRouterBench ($1e-4 to $5e-2 per query)
        lambdas = np.concatenate([[0.0], np.geomspace(0.5, 400.0, 24)])
    idx = np.arange(len(q_true))
    pts = []
    if custom_scores_fn is not None:
        weights = np.linspace(0.0, 1.0, len(lambdas))
        for pw in weights:
            sc = custom_scores_fn(float(pw))
            ch = sc.argmax(axis=1)
            pts.append((float(cost_usd[idx, ch].mean()), float(q_true[idx, ch].mean())))
    else:
        for lam in lambdas:
            ch = (q_hat - float(lam) * cost_hat).argmax(axis=1)
            pts.append((float(cost_usd[idx, ch].mean()), float(q_true[idx, ch].mean())))

    curve = np.asarray(pts, dtype=np.float64)
    best_acc = float(curve[:, 1].max())
    perf_gain_abs = float(best_acc - best_single_acc)
    perf_gain_rel = float(perf_gain_abs / max(best_single_acc, 1e-8))

    matching = curve[curve[:, 1] >= best_single_acc - 1e-9]
    if len(matching) > 0:
        min_cost = float(matching[:, 0].min())
        cost_save_rel = float((best_single_cost - min_cost) / max(best_single_cost, 1e-9))
    else:
        cost_save_rel = None

    return {
        "curve": curve,
        "best_acc": best_acc,
        "min_cost": float(curve[:, 0].min()),
        "perf_gain_abs": perf_gain_abs,
        "perf_gain_rel": perf_gain_rel,
        "cost_save_rel": cost_save_rel,
    }
