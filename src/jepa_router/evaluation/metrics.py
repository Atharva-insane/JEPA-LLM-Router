"""Routing, ranking, Pareto, calibration, and cost-latency evaluation metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

from jepa_router.config import RoutingConfig
from jepa_router.routing.engine import RoutingEngine
from jepa_router.uncertainty.calibration import brier_score, expected_calibration_error

DEFAULT_USD_LAMBDAS: tuple[float, ...] = (15.0, 45.0, 90.0)
DEFAULT_PARETO_USD_LAMBDAS: np.ndarray = np.linspace(0.0, 250.0, 35)


def compute_routing_outcomes(
    chosen: np.ndarray,
    quality_true: np.ndarray,
    cost_usd: np.ndarray,
    latency_ms: np.ndarray,
) -> dict[str, float]:
    """Evaluate realized quality, USD cost, latency, and abstention rate for decisions."""
    abstained = chosen < 0
    active = ~abstained
    if not active.any():
        return {
            "mean_quality": 0.0,
            "mean_cost_usd": 0.0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "abstention_rate": 1.0,
        }
    rows = np.where(active)[0]
    cols = chosen[active]
    q_sel = quality_true[rows, cols]
    c_sel = cost_usd[rows, cols]
    l_sel = latency_ms[rows, cols]
    return {
        "mean_quality": float(np.nanmean(q_sel)),
        "mean_cost_usd": float(np.nanmean(c_sel)),
        "mean_latency_ms": float(np.nanmean(l_sel)),
        "p95_latency_ms": float(np.nanpercentile(l_sel, 95)),
        "abstention_rate": float(abstained.mean()),
    }


def compute_regret(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    cost_usd: np.ndarray,
    lambdas: Sequence[float] = DEFAULT_USD_LAMBDAS,
    *,
    cost_hat: np.ndarray | None = None,
    risk_penalty: np.ndarray | None = None,
    risk_weight: float = 0.0,
) -> float:
    """Mean utility regret vs oracle router across USD cost-sensitivity weights."""
    c_pred = cost_usd if cost_hat is None else cost_hat
    pen = 0.0 if risk_penalty is None else risk_weight * risk_penalty
    idx = np.arange(len(q_true))
    gaps = []
    for lam in lambdas:
        ch = (q_hat - lam * c_pred - pen).argmax(axis=1)
        util = q_true[idx, ch] - lam * cost_usd[idx, ch]
        oracle = (q_true - lam * cost_usd).max(axis=1)
        gaps.append(float(np.nanmean(oracle - util)))
    return float(np.mean(gaps))


def compute_pareto_curve(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    cost_usd: np.ndarray,
    lambdas: Sequence[float] = DEFAULT_PARETO_USD_LAMBDAS,
    *,
    cost_hat: np.ndarray | None = None,
    risk_penalty: np.ndarray | None = None,
    risk_weight: float = 0.0,
) -> np.ndarray:
    """Return (K, 2) array of (mean_cost_usd, mean_quality) tracing the Pareto frontier."""
    c_pred = cost_usd if cost_hat is None else cost_hat
    pen = 0.0 if risk_penalty is None else risk_weight * risk_penalty
    idx = np.arange(len(q_true))
    pts = []
    for lam in lambdas:
        ch = (q_hat - lam * c_pred - pen).argmax(axis=1)
        pts.append((float(cost_usd[idx, ch].mean()), float(q_true[idx, ch].mean())))
    return np.asarray(pts, dtype=np.float64)


def quality_at_budget_usd(curve: np.ndarray, budget_usd: float) -> float:
    """Best empirical quality on the Pareto upper envelope at cost <= budget_usd."""
    order = np.argsort(curve[:, 0])
    costs = curve[order, 0]
    quals = np.maximum.accumulate(curve[order, 1])
    return float(np.interp(budget_usd, costs, quals))


def compute_ranking_metrics(q_hat: np.ndarray, q_true: np.ndarray) -> dict[str, float]:
    """Compute per-query model ranking metrics: Kendall tau, Spearman rho, pairwise acc, top-1."""
    taus, rhos, pair_accs = [], [], []
    n_q, n_m = q_true.shape
    for i in range(n_q):
        yt = q_true[i]
        yp = q_hat[i]
        if np.isnan(yt).any():
            continue
        if np.std(yp) < 1e-9 or np.std(yt) < 1e-9:
            taus.append(0.0)
            rhos.append(0.0)
        else:
            t_val = float(kendalltau(yt, yp).statistic)
            r_val = float(spearmanr(yt, yp).statistic)
            taus.append(0.0 if np.isnan(t_val) else t_val)
            rhos.append(0.0 if np.isnan(r_val) else r_val)
        # Pairwise ordering accuracy across distinct true scores
        correct, total = 0, 0
        for a in range(n_m):
            for b in range(a + 1, n_m):
                if abs(yt[a] - yt[b]) < 1e-4:
                    continue
                total += 1
                if (yt[a] > yt[b]) == (yp[a] > yp[b]):
                    correct += 1
        if total > 0:
            pair_accs.append(correct / total)

    top1_acc = float((q_hat.argmax(axis=1) == q_true.argmax(axis=1)).mean())
    return {
        "kendall_tau": float(np.mean(taus)) if taus else 0.0,
        "spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
        "pairwise_acc": float(np.mean(pair_accs)) if pair_accs else 0.0,
        "top1_acc": top1_acc,
    }


def evaluate_router_predictions(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    cost_usd: np.ndarray,
    latency_ms: np.ndarray,
    *,
    cost_hat: np.ndarray | None = None,
    latency_hat: np.ndarray | None = None,
    budget_points_usd: tuple[float, float] = (0.0005, 0.0015),
) -> dict[str, float]:
    """Compute a unified suite of regression, ranking, calibration, and routing metrics."""
    rmse = float(np.sqrt(np.nanmean((q_true - q_hat) ** 2)))
    ece = expected_calibration_error(q_true, q_hat)
    brier = brier_score(q_true, q_hat)
    regret = compute_regret(q_hat, q_true, cost_usd, cost_hat=cost_hat)
    curve = compute_pareto_curve(q_hat, q_true, cost_usd, cost_hat=cost_hat)
    rank = compute_ranking_metrics(q_hat, q_true)

    # Outcome at default mid cost sensitivity (lambda = 45 USD^-1)
    engine = RoutingEngine(RoutingConfig(cost_weight=45.0, risk_weight=0.0))
    c_pred = cost_usd if cost_hat is None else cost_hat
    l_pred = latency_ms if latency_hat is None else latency_hat
    dec = engine.decide(q_hat, c_pred, l_pred)
    outcomes = compute_routing_outcomes(dec.chosen_model_idx, q_true, cost_usd, latency_ms)

    return {
        "rmse": rmse,
        "ece": ece,
        "brier": brier,
        "regret": regret,
        "q_at_low_budget": quality_at_budget_usd(curve, budget_points_usd[0]),
        "q_at_mid_budget": quality_at_budget_usd(curve, budget_points_usd[1]),
        **rank,
        **outcomes,
    }
