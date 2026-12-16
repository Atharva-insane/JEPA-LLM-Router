"""Metrics, statistical hypothesis tests, bootstrap CIs, and benchmark suites."""

from jepa_router.evaluation.benchmarks import (
    evaluate_predictions_on_dataset,
    matrix_meta_for_dataset,
    train_jepa_router,
)
from jepa_router.evaluation.metrics import (
    DEFAULT_PARETO_USD_LAMBDAS,
    DEFAULT_USD_LAMBDAS,
    compute_pareto_curve,
    compute_ranking_metrics,
    compute_regret,
    compute_routing_outcomes,
    evaluate_router_predictions,
    quality_at_budget_usd,
)
from jepa_router.evaluation.stats import (
    adjust_pvalues,
    bootstrap_ci,
    cohens_d_paired,
    compare_multiple_methods,
    paired_comparison,
    rank_biserial_paired,
)

__all__ = [
    "DEFAULT_PARETO_USD_LAMBDAS",
    "DEFAULT_USD_LAMBDAS",
    "adjust_pvalues",
    "bootstrap_ci",
    "cohens_d_paired",
    "compare_multiple_methods",
    "compute_pareto_curve",
    "compute_ranking_metrics",
    "compute_regret",
    "compute_routing_outcomes",
    "evaluate_predictions_on_dataset",
    "evaluate_router_predictions",
    "matrix_meta_for_dataset",
    "paired_comparison",
    "quality_at_budget_usd",
    "rank_biserial_paired",
    "train_jepa_router",
]
