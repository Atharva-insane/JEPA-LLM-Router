"""Generate Markdown benchmark tables and validate completeness without fabricating data."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from jepa_router.evaluation import bootstrap_ci


def _fmt(mean: float | None, std: float | None = None, precision: int = 4) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "N/A (not measured)"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{precision}f}"
    return f"{mean:.{precision}f} ± {std:.{precision}f}"


def validate_results_completeness(results_root: Path) -> dict[str, dict[str, Any]]:
    """Inspect expected benchmark artifact files and report presence/missing status."""
    expected = {
        "main": results_root / "main" / "main_summary.json",
        "ablations": results_root / "ablations" / "ablation_summary.json",
        "generalization": results_root / "generalization" / "generalization_summary.json",
        "calibration": results_root / "calibration" / "calibration_summary.json",
        "onboarding": results_root / "onboarding" / "onboarding_summary.json",
        "efficiency": results_root / "efficiency" / "efficiency_summary.json",
    }
    status: dict[str, dict[str, Any]] = {}
    for name, path in expected.items():
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            status[name] = {"available": True, "path": str(path), "data": data}
        else:
            status[name] = {"available": False, "path": str(path), "data": None}
    return status


def _load_report(report_path: str | Path) -> dict[str, Any] | None:
    p = Path(report_path)
    if not p.is_absolute():
        p = Path.cwd() / p
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def build_main_table(main_data: dict[str, Any]) -> str:
    """Build Markdown table aggregating main benchmark results across seeds per world."""
    lines: list[str] = []
    for world, rep_path in main_data.get("world_reports", {}).items():
        rep = _load_report(rep_path)
        if rep is None:
            lines.append(f"### World: `{world}` — *Missing report file `{rep_path}`*")
            continue
        lines.extend([
            f"### Main Benchmark — `{world}`",
            "",
            "| Method | Quality (↑) | Regret (↓) | Cost USD (↓) | Latency ms | Top-1 Acc (↑) | ECE (↓) | Holm p-adj (vs JEPA) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        agg = rep.get("aggregated", {})
        paired = rep.get("paired_comparisons", {}).get("regret_diff_ref_minus_other", {})
        for method, mstats in agg.items():
            q = mstats.get("quality", {})
            reg = mstats.get("regret", {})
            c = mstats.get("cost", {})
            lat = mstats.get("latency", {})
            acc = mstats.get("selection_accuracy", {})
            ece = mstats.get("calibration_error", {})
            if method == "jepa":
                p_str = "ref"
            elif method in paired:
                p_val = paired[method].get("wilcoxon_pvalue_adj", float("nan"))
                d_val = paired[method].get("cohens_d", float("nan"))
                p_str = f"p={p_val:.2e} (d={d_val:+.2f})"
            else:
                p_str = "N/A"
            lines.append(
                f"| `{method}` | {_fmt(q.get('mean'), q.get('std'), 4)} | {_fmt(reg.get('mean'), reg.get('std'), 4)} "
                f"| {_fmt(c.get('mean'), c.get('std'), 6)} | {_fmt(lat.get('mean'), lat.get('std'), 1)} "
                f"| {_fmt(acc.get('mean'), acc.get('std'), 3)} | {_fmt(ece.get('mean'), ece.get('std'), 4)} | {p_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def build_ablation_table(abl_data: dict[str, Any]) -> str:
    lines: list[str] = []
    for world, rep_path in abl_data.get("world_reports", {}).items():
        rep = _load_report(rep_path)
        if rep is None:
            continue
        agg = rep.get("aggregated", {})
        jepa_reg = agg.get("jepa", {}).get("regret", {}).get("mean")
        paired = rep.get("paired_comparisons", {}).get("regret_diff_ref_minus_other", {})
        lines.extend([
            f"### Representation Ablations — `{world}`",
            "",
            "| Variant | Quality (↑) | Regret (↓) | Δ Regret vs Full JEPA | Kendall τ (↑) | Holm p-adj |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for method, mstats in agg.items():
            reg = mstats.get("regret", {})
            q = mstats.get("quality", {})
            tau = mstats.get("kendall_tau", {})
            delta = (
                f"{reg['mean'] - jepa_reg:+.4f}"
                if (jepa_reg is not None and "mean" in reg)
                else "N/A"
            )
            p_str = "ref" if method == "jepa" else (
                f"{paired[method]['wilcoxon_pvalue_adj']:.2e}" if method in paired else "N/A"
            )
            lines.append(
                f"| `{method}` | {_fmt(q.get('mean'), q.get('std'), 4)} | {_fmt(reg.get('mean'), reg.get('std'), 4)} "
                f"| {delta} | {_fmt(tau.get('mean'), tau.get('std'), 3)} | {p_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def build_generalization_table(gen_data: dict[str, Any]) -> str:
    lines = [
        "### Generalization Across IID, Temporal, and Distribution-Shift Regimes",
        "",
        "| World / Condition | `jepa` Regret | `frozen_ridge` Regret | `supervised_transformer` Regret | `supervised_same_arch` Regret | `strongest` Regret |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, rep_path in gen_data.get("condition_reports", {}).items():
        rep = _load_report(rep_path)
        if rep is None:
            continue
        agg = rep.get("aggregated", {})
        cells = []
        for m in ("jepa", "frozen_ridge", "supervised_transformer", "supervised_same_arch", "strongest"):
            r = agg.get(m, {}).get("regret", {})
            cells.append(_fmt(r.get("mean"), r.get("std"), 4) if "mean" in r else "N/A")
        lines.append(f"| `{cname}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def build_calibration_table(cal_data: dict[str, Any]) -> str:
    rows = cal_data.get("rows", [])
    if not rows:
        return "*No calibration rows executed.*\n"
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["variant"], row["regime"]), []).append(row)

    lines = [
        "### Uncertainty & Calibration Benchmark (Aggregated Across Worlds & Seeds)",
        "",
        "| Variant | Regime | ECE (↓) | Brier (↓) | NLL | Conformal Cov. | Interval Width | AURC (Total Std) | OOD AUROC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (var, reg), grp in sorted(grouped.items()):
        def _m(k: str, p: int = 4) -> str:
            vals = [float(r[k]) for r in grp if not math.isnan(float(r[k]))]
            if not vals:
                return "N/A"
            ci = bootstrap_ci(vals, n_bootstrap=200, seed=0)
            return _fmt(ci["mean"], ci["std"], p)

        lines.append(
            f"| `{var}` | `{reg}` | {_m('ece')} | {_m('brier')} | {_m('nll', 3)} "
            f"| {_m('conformal_coverage', 3)} | {_m('conformal_width', 3)} "
            f"| {_m('aurc_total_std', 4)} | {_m('ood_auroc', 3)} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_onboarding_table(onb_data: dict[str, Any]) -> str:
    rows = onb_data.get("rows", [])
    if not rows:
        return "*No onboarding rows executed.*\n"
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["strategy"], int(row["budget_k"])), []).append(row)

    lines = [
        "### Unseen-Model Onboarding Benchmark (Held-Out New LLM Families)",
        "",
        "| Strategy | Labels (k) | Unseen RMSE (↓) | Kendall τ (↑) | Pairwise Acc (↑) | Overall Regret (↓) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (strat, k), grp in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        def _m(key: str, p: int = 4) -> str:
            vals = [float(r[key]) for r in grp]
            ci = bootstrap_ci(vals, n_bootstrap=200, seed=0)
            return _fmt(ci["mean"], ci["std"], p)

        lines.append(
            f"| `{strat}` | {k} | {_m('rmse_unseen', 4)} | {_m('kendall_tau', 3)} "
            f"| {_m('pairwise_acc', 3)} | {_m('regret', 4)} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_efficiency_table(eff_data: dict[str, Any]) -> str:
    rows = eff_data.get("rows", [])
    if not rows:
        return "*No efficiency rows executed.*\n"
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)

    lines = [
        "### Computational Efficiency Benchmark (CPU Profiling)",
        "",
        "| Method | Train Time (s) | Router Latency (ms/q) | Overhead % vs LLM | Throughput (QPS) | Peak Mem (MB) | Params | Ckpt (KB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, grp in grouped.items():
        def _m(k: str, p: int = 2) -> str:
            vals = [float(r[k]) for r in grp]
            return f"{np.mean(vals):.{p}f}"
        params = int(np.mean([r["param_count"] for r in grp]))
        lines.append(
            f"| `{method}` | {_m('train_time_sec', 2)} | {_m('router_inference_ms', 3)} "
            f"| {_m('router_overhead_pct', 3)}% | {_m('throughput_qps', 1)} "
            f"| {_m('peak_train_memory_mb', 1)} | {params:,} | {_m('checkpoint_kb', 1)} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_all_tables(results_root: str | Path = "benchmarks/results") -> dict[str, str]:
    root = Path(results_root)
    status = validate_results_completeness(root)
    tables: dict[str, str] = {}
    tables["main"] = build_main_table(status["main"]["data"]) if status["main"]["available"] else "*Main benchmark not yet executed (`benchmarks/results/main/main_summary.json` missing).*\n"
    tables["ablations"] = build_ablation_table(status["ablations"]["data"]) if status["ablations"]["available"] else "*Ablation suite not yet executed.*\n"
    tables["generalization"] = build_generalization_table(status["generalization"]["data"]) if status["generalization"]["available"] else "*Generalization suite not yet executed.*\n"
    tables["calibration"] = build_calibration_table(status["calibration"]["data"]) if status["calibration"]["available"] else "*Calibration suite not yet executed.*\n"
    tables["onboarding"] = build_onboarding_table(status["onboarding"]["data"]) if status["onboarding"]["available"] else "*Onboarding suite not yet executed.*\n"
    tables["efficiency"] = build_efficiency_table(status["efficiency"]["data"]) if status["efficiency"]["available"] else "*Efficiency suite not yet executed.*\n"
    return tables


if __name__ == "__main__":
    all_t = generate_all_tables()
    for sec, md in all_t.items():
        print(f"===== {sec.upper()} =====")
        print(md)
