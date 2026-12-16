"""Additive integration with the official LLMRouterBench benchmark (arXiv:2601.07206)."""

from jepa_router.integrations.llmrouterbench.baselines import (
    AvengersProRouter,
    AvengersRouter,
    EmbedLLMMFRouter,
    FrugalGPTCascadeRouter,
    GraphRouterBaseline,
    LLMRouterBenchBestSingle,
    LLMRouterBenchRandom,
    RouterDCRouter,
)
from jepa_router.integrations.llmrouterbench.loader import (
    LLMRouterBenchDataConfig,
    estimate_preinvocation_costs_from_train,
    load_llmrouterbench_records,
    records_to_routing_dataset,
    split_llmrouterbench_dataset,
)
from jepa_router.integrations.llmrouterbench.metrics import (
    compute_pareto_distance,
    evaluate_performance_cost_frontier,
    evaluate_performance_oriented,
)

__all__ = [
    "AvengersProRouter",
    "AvengersRouter",
    "EmbedLLMMFRouter",
    "FrugalGPTCascadeRouter",
    "GraphRouterBaseline",
    "LLMRouterBenchBestSingle",
    "LLMRouterBenchDataConfig",
    "LLMRouterBenchRandom",
    "RouterDCRouter",
    "compute_pareto_distance",
    "estimate_preinvocation_costs_from_train",
    "evaluate_performance_cost_frontier",
    "evaluate_performance_oriented",
    "load_llmrouterbench_records",
    "records_to_routing_dataset",
    "split_llmrouterbench_dataset",
]
