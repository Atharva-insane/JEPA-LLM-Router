"""Milestone 1 acceptance tests: legacy preservation, configs, reproducibility, and checkpointing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_router.config import ProjectConfig
from jepa_router.utils import (
    ExperimentTracker,
    compute_config_fingerprint,
    compute_fingerprint,
    get_logger,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_legacy_files_preserved() -> None:
    expected = [
        "baselines.py",
        "data.py",
        "demo.py",
        "evaluate.py",
        "models.py",
        "README.md",
        "run_experiments.py",
        "train_jepa.py",
    ]
    legacy_dir = REPO_ROOT / "legacy"
    assert legacy_dir.is_dir()
    for fname in expected:
        fpath = legacy_dir / fname
        assert fpath.is_file(), f"Missing legacy file: {fpath}"
        assert fpath.stat().st_size > 0


def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    cfg = ProjectConfig()
    cfg.validate()
    cfg_path = tmp_path / "config.json"
    cfg.to_json(cfg_path)

    loaded = ProjectConfig.from_json(cfg_path)
    assert loaded.to_dict() == cfg.to_dict()
    assert compute_config_fingerprint(cfg) == compute_config_fingerprint(loaded)

    bad = ProjectConfig()
    bad.encoder.ema_tau_start = 0.999
    bad.encoder.ema_tau_end = 0.95
    with pytest.raises(ValueError, match="EMA momentum"):
        bad.validate()

    bad_source = ProjectConfig()
    bad_source.data.source = "jsonl"
    bad_source.data.dataset_path = None
    with pytest.raises(ValueError, match="dataset_path"):
        bad_source.validate()


def test_seed_everything_determinism() -> None:
    seed_everything(123)
    a_np = np.random.randn(5)
    a_th = torch.randn(5)

    seed_everything(123)
    b_np = np.random.randn(5)
    b_th = torch.randn(5)

    np.testing.assert_allclose(a_np, b_np)
    assert torch.allclose(a_th, b_th)


def test_fingerprint_invariance_and_sensitivity() -> None:
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    d1 = {"b": 2, "a": arr, "nested": {"x": 1, "y": "ok"}}
    d2 = {"nested": {"y": "ok", "x": 1}, "a": arr.copy(), "b": 2}
    assert compute_fingerprint(d1) == compute_fingerprint(d2)

    arr_mod = arr.copy()
    arr_mod[0, 0] = 99.0
    d3 = {"b": 2, "a": arr_mod, "nested": {"x": 1, "y": "ok"}}
    assert compute_fingerprint(d1) != compute_fingerprint(d3)


def test_checkpoint_versioning_and_provenance(tmp_path: Path) -> None:
    layer = torch.nn.Linear(4, 2)
    ckpt_path = save_checkpoint(
        tmp_path / "model.pt",
        layer.state_dict(),
        model_class="DummyLinear",
        config_hash="cfg_abc",
        train_fingerprint="train_123",
        cal_fingerprint="cal_456",
        seed=7,
        metrics={"val_loss": 0.12},
    )

    state, meta, _ = load_checkpoint(
        ckpt_path,
        expected_config_hash="cfg_abc",
        expected_train_fingerprint="train_123",
    )
    assert meta.model_class == "DummyLinear"
    assert meta.seed == 7
    assert meta.metrics["val_loss"] == pytest.approx(0.12)
    assert torch.allclose(state["weight"], layer.state_dict()["weight"])

    with pytest.raises(ValueError, match="Config hash mismatch"):
        load_checkpoint(ckpt_path, expected_config_hash="wrong")

    with pytest.raises(ValueError, match="Train dataset fingerprint mismatch"):
        load_checkpoint(ckpt_path, expected_train_fingerprint="wrong")


def test_structured_logging_and_tracker(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = get_logger("jepa_router.test", json_log_path=log_path)
    logger.info("hello", extra={"structured": {"stage": "m1", "ok": True}})

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["message"] == "hello"
    assert parsed["stage"] == "m1"

    tracker = ExperimentTracker(tmp_path / "run", "test_exp", "hash_0")
    tracker.log_metrics("audit", 1, {"r2": 0.91})
    metric_lines = tracker.metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(metric_lines) == 1
    assert json.loads(metric_lines[0])["metrics"]["r2"] == pytest.approx(0.91)
