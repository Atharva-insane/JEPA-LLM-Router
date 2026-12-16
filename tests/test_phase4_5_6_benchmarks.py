"""Phase 4, 5 & 6 verification tests: benchmark suites, missing-result validation, and report generation."""

from __future__ import annotations

from pathlib import Path

from benchmarks.run_benchmarks import SUITES
from scripts.generate_benchmark_report import generate_reports
from scripts.generate_tables import validate_results_completeness


def test_missing_results_never_fabricated(tmp_path: Path) -> None:
    status = validate_results_completeness(tmp_path)
    assert all(not v["available"] for v in status.values())
    rep_path, fail_path = generate_reports(results_root=tmp_path, reports_dir=tmp_path / "reports")
    text = rep_path.read_text(encoding="utf-8")
    assert "NOT EXECUTED" in text
    assert "not yet executed" in text.lower()
    assert fail_path.exists()


def test_fast_benchmark_suites_and_report_pipeline(tmp_path: Path) -> None:
    # Verify all 6 suite entrypoints exist and isolate test writes inside tmp_path
    assert set(SUITES.keys()) == {"main", "ablations", "generalization", "calibration", "onboarding", "efficiency"}
    cal = SUITES["calibration"](fast=True, output_dir=tmp_path / "calibration")
    assert len(cal["rows"]) > 0
    onb = SUITES["onboarding"](fast=True, output_dir=tmp_path / "onboarding")
    assert len(onb["rows"]) > 0
    eff = SUITES["efficiency"](fast=True, output_dir=tmp_path / "efficiency")
    assert len(eff["rows"]) > 0
    assert all("router_inference_ms" in r for r in eff["rows"])

    rep_path, fail_path = generate_reports(results_root=tmp_path, reports_dir=tmp_path / "reports")
    assert rep_path.exists()
    assert fail_path.exists()
