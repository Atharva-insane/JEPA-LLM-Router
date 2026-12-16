"""Model capability profiles for task-level priors and offline simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

from jepa_router.registry.model_spec import ModelSpec


@dataclass
class CapabilityProfile:
    """Task-level capability estimates and domain strengths for a registered LLM."""

    model_id: str
    task_scores: dict[str, float] = field(default_factory=dict)
    default_score: float = 0.5

    def score_for_task(self, task_category: str) -> float:
        return float(self.task_scores.get(task_category, self.default_score))

    def update(self, task_category: str, score: float) -> None:
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"Capability score must be in [0, 1], got {score}")
        self.task_scores[task_category] = float(score)

    @classmethod
    def from_spec(cls, spec: ModelSpec) -> "CapabilityProfile":
        return cls(model_id=spec.model_id, task_scores=spec.capability_dict())
