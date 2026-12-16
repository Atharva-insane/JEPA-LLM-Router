"""Backward-compatible routing engine delegating to `jepa_router.decision`."""

from jepa_router.decision.selection import DecisionEngine as RoutingEngine
from jepa_router.decision.selection import RoutingDecision

__all__ = ["RoutingDecision", "RoutingEngine"]
