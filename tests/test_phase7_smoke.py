"""Phase 7 integration test verifying the 12-step end-to-end smoke test."""

from __future__ import annotations

from pathlib import Path

from scripts.smoke_test import run_smoke_test


def test_phase7_twelve_step_smoke(tmp_path: Path) -> None:
    res = run_smoke_test(work_dir=tmp_path)
    assert res["passed"] is True
    assert (tmp_path / "smoke_router.pt").exists()
    assert (tmp_path / "smoke_report.json").exists()
