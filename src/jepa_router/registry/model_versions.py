"""Model version tracking and deprecation/rollout state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class ModelVersionRecord:
    """Immutable snapshot of a model version registration event."""

    model_id: str
    version: str
    registered_utc: str
    active: bool = True
    notes: str = ""


class VersionTracker:
    """Tracks historical and active versions per model_id."""

    def __init__(self) -> None:
        self._history: dict[str, list[ModelVersionRecord]] = {}

    def record(self, model_id: str, version: str, *, active: bool = True, notes: str = "") -> None:
        entries = self._history.setdefault(model_id, [])
        if any(e.version == version for e in entries):
            return
        entries.append(
            ModelVersionRecord(
                model_id=model_id,
                version=version,
                registered_utc=datetime.now(timezone.utc).isoformat(),
                active=active,
                notes=notes,
            )
        )

    def active_version(self, model_id: str) -> str | None:
        entries = self._history.get(model_id, [])
        for entry in reversed(entries):
            if entry.active:
                return entry.version
        return entries[-1].version if entries else None

    def versions_for(self, model_id: str) -> list[ModelVersionRecord]:
        return list(self._history.get(model_id, []))
