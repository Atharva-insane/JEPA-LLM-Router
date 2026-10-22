"""evaluate.py -- routing decision rule and metrics."""
import numpy as np

REGRET_LAMS = (0.1, 0.3, 0.6)          # cost-sensitivity settings averaged for the headline number
PARETO_LAMS = np.linspace(0, 1.5, 40)


def choose(q_hat, cost, lam):
    """The router: pick the model with best predicted (quality - lam * cost)."""
    return (q_hat - lam * cost[None]).argmax(1)


def outcome(Q, cost, choice):
    idx = np.arange(len(Q))
    return Q[idx, choice].mean(), cost[choice].mean()


def pareto(q_hat, Q, cost, lams=PARETO_LAMS):
    pts = [outcome(Q, cost, choose(q_hat, cost, l)) for l in lams]
    return np.array([(c, q) for q, c in pts])          # columns: cost, quality


def regret(q_hat, Q, cost, lams=REGRET_LAMS):
    """Mean utility gap to the oracle router (lower is better)."""
    idx = np.arange(len(Q)); gaps = []
    for l in lams:
        ch = choose(q_hat, cost, l)
        util = Q[idx, ch] - l * cost[ch]
        best = (Q - l * cost[None]).max(1)
        gaps.append((best - util).mean())
    return float(np.mean(gaps))


def quality_at_budget(curve, budget):
    """Best quality reachable at average cost <= budget (upper envelope, interpolated)."""
    c, q = curve[:, 0], np.maximum.accumulate(curve[np.argsort(curve[:, 0])][:, 1])
    c = np.sort(c)
    return float(np.interp(budget, c, q))
