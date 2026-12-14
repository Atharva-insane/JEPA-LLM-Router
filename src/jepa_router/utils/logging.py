"""Structured logging and JSONL experiment tracking."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "structured", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, default=str)


def get_logger(name: str, json_log_path: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a structured logger with optional JSONL file sink."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(console)
    if json_log_path is not None:
        path = Path(json_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = [
            h for h in logger.handlers if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path.resolve()
        ]
        if not existing:
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(_JsonFormatter())
            logger.addHandler(fh)
    return logger


class ExperimentTracker:
    """Lightweight reproducible experiment tracker writing metrics and metadata to JSONL."""

    def __init__(self, run_dir: str | Path, experiment_name: str, config_hash: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.config_hash = config_hash
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.meta_path = self.run_dir / "run_meta.json"
        self.meta_path.write_text(
            json.dumps(
                {
                    "experiment_name": experiment_name,
                    "config_hash": config_hash,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def log_metrics(self, stage: str, step: int, metrics: dict[str, Any]) -> None:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "step": int(step),
            "metrics": metrics,
        }
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
