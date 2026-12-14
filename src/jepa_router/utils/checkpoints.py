"""Versioned model checkpointing with dataset and config fingerprint checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_SCHEMA_VERSION = "1.0.0"


@dataclass
class CheckpointMetadata:
    """Provenance metadata embedded inside every saved checkpoint."""

    schema_version: str
    model_class: str
    config_hash: str
    train_fingerprint: str
    cal_fingerprint: str | None
    seed: int
    git_revision: str
    created_utc: str
    metrics: dict[str, float]


def save_checkpoint(
    path: str | Path,
    model_state: dict[str, Any],
    *,
    model_class: str,
    config_hash: str,
    train_fingerprint: str,
    seed: int,
    cal_fingerprint: str | None = None,
    git_revision: str = "unknown",
    metrics: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights alongside versioned provenance metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = CheckpointMetadata(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_class=model_class,
        config_hash=config_hash,
        train_fingerprint=train_fingerprint,
        cal_fingerprint=cal_fingerprint,
        seed=seed,
        git_revision=git_revision,
        created_utc=datetime.now(timezone.utc).isoformat(),
        metrics=metrics or {},
    )
    payload = {
        "metadata": asdict(meta),
        "model_state": model_state,
        "extra": extra or {},
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    *,
    expected_config_hash: str | None = None,
    expected_train_fingerprint: str | None = None,
    map_location: str = "cpu",
) -> tuple[dict[str, Any], CheckpointMetadata, dict[str, Any]]:
    """Load a versioned checkpoint and optionally verify config/dataset provenance."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    meta = CheckpointMetadata(**payload["metadata"])
    if meta.schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible checkpoint schema {meta.schema_version!r} != {CHECKPOINT_SCHEMA_VERSION!r}"
        )
    if expected_config_hash is not None and meta.config_hash != expected_config_hash:
        raise ValueError(
            f"Config hash mismatch: checkpoint={meta.config_hash} expected={expected_config_hash}"
        )
    if expected_train_fingerprint is not None and meta.train_fingerprint != expected_train_fingerprint:
        raise ValueError(
            f"Train dataset fingerprint mismatch: checkpoint={meta.train_fingerprint} "
            f"expected={expected_train_fingerprint}"
        )
    return payload["model_state"], meta, payload.get("extra", {})
