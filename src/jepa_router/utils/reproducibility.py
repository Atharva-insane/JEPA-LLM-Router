"""Deterministic seeding and canonical SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest(),
        }
    if isinstance(obj, torch.Tensor):
        arr = obj.detach().cpu().numpy()
        return _canonicalize(arr)
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return _canonicalize(obj.to_dict())
    return obj


def compute_fingerprint(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of arbitrary structured data."""
    canonical = json.dumps(_canonicalize(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_config_fingerprint(config: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for a configuration object."""
    return compute_fingerprint(config)


def get_git_revision() -> str:
    """Return current git HEAD hash if available, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"
