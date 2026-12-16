"""Generate all 9 publication-quality benchmark figures strictly from measured outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.generate_tables import _load_report, validate_results_completeness


plt.rcParams.update({
    "figure.dpi": 140,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})


def _plot_main_and_regret(main_data: dict[str, Any], fig_dir: Path) -> list[str]:
    saved: list[str] = []
    world_reports = main_data.get("world_reports", {})
    loaded = {w: _load_report(p) for w, p in world_reports.items()}
    loaded = {w: r for w, r in loaded.items() if r is not None}
    if not loaded:
        return saved

    focus_methods = [
        "jepa",
        "latent_regression",
        "supervised_same_arch",
        "supervised_transformer",
        "frozen_ridge",
        "xgboost",
        "cheapest",
        "strongest",
    ]
    worlds = list(loaded.keys())
    present = [m for m in focus_methods if any(m in loaded[w]["aggregated"] for w in worlds)]

    # 1. Main benchmark comparison (Quality & Regret side by side)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(present))
    width = 0.78 / max(1, len(worlds))
    for i, w in enumerate(worlds):
        agg = loaded[w]["aggregated"]
        qs = [agg.get(m, {}).get("quality", {}).get("mean", np.nan) for m in present]
        q_err = [1.96 * agg.get(m, {}).get("quality", {}).get("std", 0.0) for m in present]
        regs = [agg.get(m, {}).get("regret", {}).get("mean", np.nan) for m in present]
        r_err = [1.96 * agg.get(m, {}).get("regret", {}).get("std", 0.0) for m in present]
        offset = (i - (len(worlds) - 1) / 2.0) * width
        axes[0].bar(x + offset, qs, width, yerr=q_err, label=w, capsize=2.5, alpha=0.88)
        axes[1].bar(x + offset, regs, width, yerr=r_err, label=w, capsize=2.5, alpha=0.88)

    for ax, title, ylabel in (
        (axes[0], "Mean Selected Response Quality (↑)", "Realized Quality"),
        (axes[1], "Utility Regret vs Oracle (↓)", "Mean Regret"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(present, rotation=32, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Main Routing Benchmark Comparison (95% Error Bars Across Seeds)", y=1.02)
    fig.tight_layout()
    p1 = fig_dir / "main_benchmark_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Pareto frontier (Quality vs Cost USD)
    pareto = main_data.get("pareto_curves", {})
    p_worlds = [w for w in worlds if w in pareto]
    if p_worlds:
        fig, axes = plt.subplots(1, len(p_worlds), figsize=(5.0 * len(p_worlds), 4.2), squeeze=False)
        curve_methods = ["oracle", "jepa", "frozen_ridge", "supervised_transformer", "supervised_same_arch", "latent_regression", "xgboost"]
        for idx, w in enumerate(p_worlds):
            ax = axes[0, idx]
            for m in curve_methods:
                if m in pareto[w]:
                    pts = np.asarray(pareto[w][m], dtype=np.float64)
                    order = np.argsort(pts[:, 0])
                    lw = 2.4 if m == "jepa" else (1.8 if m == "oracle" else 1.4)
                    ls = "--" if m == "oracle" else "-"
                    ax.plot(pts[order, 0] * 1000.0, pts[order, 1], ls=ls, lw=lw, label=m)
            ax.set_title(w)
            ax.set_xlabel("Mean Cost ($ per 1k queries)")
            ax.set_ylabel("Mean Realized Quality")
            ax.legend(frameon=False, fontsize=7.5)
        fig.suptitle("Quality vs. Cost Pareto Frontier", y=1.02)
        fig.tight_layout()
        p2 = fig_dir / "pareto_frontier.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p2))

    # 3. Routing regret comparison across worlds (horizontal dot+CI plot)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    all_methods = [m for m in loaded[worlds[0]]["aggregated"] if m != "oracle"]
    y = np.arange(len(all_methods))
    for i, w in enumerate(worlds):
        agg = loaded[w]["aggregated"]
        means = [agg.get(m, {}).get("regret", {}).get("mean", np.nan) for m in all_methods]
        lo = [agg.get(m, {}).get("regret", {}).get("ci_low", mval) for m, mval in zip(all_methods, means)]
        hi = [agg.get(m, {}).get("regret", {}).get("ci_high", mval) for m, mval in zip(all_methods, means)]
        xerr = [np.subtract(means, lo), np.subtract(hi, means)]
        ax.errorbar(means, y + (i - 1) * 0.18, xerr=xerr, fmt="o", capsize=3, label=w)
    ax.set_yticks(y)
    ax.set_yticklabels(all_methods)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Routing Regret vs Oracle (↓ lower is better)")
    ax.set_title("Routing Regret Across Worlds with Bootstrap 95% CIs")
    ax.legend(frameon=False)
    fig.tight_layout()
    p3 = fig_dir / "routing_regret_comparison.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 9. Category performance breakdown
    cats = main_data.get("category_breakdown", {})
    w0 = worlds[0]
    if w0 in cats and cats[w0]:
        methods_cat = list(cats[w0].keys())
        task_names = sorted({t for m in methods_cat for t in cats[w0][m]})
        if task_names:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            x = np.arange(len(task_names))
            width = 0.8 / max(1, len(methods_cat))
            for i, m in enumerate(methods_cat):
                vals = [cats[w0][m].get(t, {}).get("mean_regret", np.nan) for t in task_names]
                ax.bar(x + (i - (len(methods_cat) - 1) / 2.0) * width, vals, width, label=m)
            ax.set_xticks(x)
            ax.set_xticklabels(task_names)
            ax.set_ylabel("Mean Regret (↓)")
            ax.set_title(f"Routing Regret Breakdown by Query Category ({w0})")
            ax.legend(frameon=False, fontsize=8, ncol=2)
            fig.tight_layout()
            p9 = fig_dir / "category_performance_breakdown.png"
            fig.savefig(p9, bbox_inches="tight")
            plt.close(fig)
            saved.append(str(p9))
    return saved


def _plot_ablations(abl_data: dict[str, Any], fig_dir: Path) -> str | None:
    loaded = {w: _load_report(p) for w, p in abl_data.get("world_reports", {}).items()}
    loaded = {w: r for w, r in loaded.items() if r is not None}
    if not loaded:
        return None
    worlds = list(loaded.keys())
    variants = list(loaded[worlds[0]]["aggregated"].keys())
    mat = np.zeros((len(variants), len(worlds)), dtype=np.float64)
    for j, w in enumerate(worlds):
        agg = loaded[w]["aggregated"]
        base_reg = agg.get("jepa", {}).get("regret", {}).get("mean", 0.0)
        for i, v in enumerate(variants):
            mat[i, j] = agg.get(v, {}).get("regret", {}).get("mean", np.nan) - base_reg

    fig, ax = plt.subplots(figsize=(6.8, max(4.2, 0.45 * len(variants))))
    im = ax.imshow(mat, cmap="coolwarm", aspect="auto", vmin=-0.015, vmax=0.025)
    ax.set_xticks(np.arange(len(worlds)))
    ax.set_xticklabels(worlds, rotation=15, ha="right")
    ax.set_yticks(np.arange(len(variants)))
    ax.set_yticklabels(variants)
    for i in range(len(variants)):
        for j in range(len(worlds)):
            if not math.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.4f}", ha="center", va="center", color="black", fontsize=8.5)
    fig.colorbar(im, ax=ax, label="Δ Regret vs Full JEPA (red = worse than Full JEPA)")
    ax.set_title("Representation & Loss Ablation Heatmap")
    fig.tight_layout()
    out = fig_dir / "ablation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _plot_calibration(cal_data: dict[str, Any], fig_dir: Path) -> str | None:
    rel = cal_data.get("reliability_diagrams", {})
    rows = cal_data.get("rows", [])
    if not rel and not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    for var, bins in rel.items():
        confs = np.asarray(bins["bin_confidence"], dtype=np.float64)
        accs = np.asarray(bins["bin_accuracy"], dtype=np.float64)
        mask = ~np.isnan(accs)
        axes[0].plot(confs[mask], accs[mask], marker="o", label=var)
    axes[0].set_xlabel("Predicted Quality Confidence")
    axes[0].set_ylabel("Empirical Observed Quality")
    axes[0].set_title("Reliability Diagram (IID Held-Out Test)")
    axes[0].legend(frameon=False)

    # Panel 2: AURC comparison (IID vs OOD)
    regimes = sorted({r["regime"] for r in rows})
    variants = sorted({r["variant"] for r in rows})
    x = np.arange(len(regimes))
    width = 0.78 / max(1, len(variants))
    for i, var in enumerate(variants):
        vals = [
            float(np.mean([r["aurc_total_std"] for r in rows if r["variant"] == var and r["regime"] == reg]))
            for reg in regimes
        ]
        axes[1].bar(x + (i - (len(variants) - 1) / 2.0) * width, vals, width, label=var)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes)
    axes[1].set_ylabel("AURC (↓ lower = better risk ordering)")
    axes[1].set_title("Selective Risk-Coverage AURC Under IID & Shift")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    out = fig_dir / "calibration_reliability_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _plot_generalization(gen_data: dict[str, Any], fig_dir: Path) -> str | None:
    creps = {k: _load_report(v) for k, v in gen_data.get("condition_reports", {}).items()}
    creps = {k: v for k, v in creps.items() if v is not None}
    if not creps:
        return None
    conds = list(creps.keys())
    methods = [m for m in ("jepa", "frozen_ridge", "supervised_transformer", "supervised_same_arch", "strongest")
               if any(m in creps[c]["aggregated"] for c in conds)]
    fig, ax = plt.subplots(figsize=(max(9, 1.15 * len(conds)), 4.8))
    x = np.arange(len(conds))
    width = 0.82 / max(1, len(methods))
    for i, m in enumerate(methods):
        vals = [creps[c]["aggregated"].get(m, {}).get("regret", {}).get("mean", np.nan) for c in conds]
        ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, vals, width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=32, ha="right")
    ax.set_ylabel("Mean Utility Regret (↓)")
    ax.set_title("Generalization Performance Across Splits and Distribution Shifts")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    out = fig_dir / "generalization_performance.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _plot_onboarding(onb_data: dict[str, Any], fig_dir: Path) -> str | None:
    rows = onb_data.get("rows", [])
    if not rows:
        return None
    strategies = sorted({r["strategy"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for strat in strategies:
        pts_k = sorted({int(r["budget_k"]) for r in rows if r["strategy"] == strat})
        rmses = [float(np.mean([r["rmse_unseen"] for r in rows if r["strategy"] == strat and int(r["budget_k"]) == k])) for k in pts_k]
        regs = [float(np.mean([r["regret"] for r in rows if r["strategy"] == strat and int(r["budget_k"]) == k])) for k in pts_k]
        if len(pts_k) == 1:
            axes[0].axhline(rmses[0], linestyle="--", label=f"{strat} (k={pts_k[0]})")
            axes[1].axhline(regs[0], linestyle="--", label=f"{strat} (k={pts_k[0]})")
        else:
            axes[0].plot(pts_k, rmses, marker="o", label=strat)
            axes[1].plot(pts_k, regs, marker="o", label=strat)

    axes[0].set_title("Unseen-Model Quality RMSE vs Sample Budget")
    axes[0].set_xlabel("Onboarding Samples (k)")
    axes[0].set_ylabel("RMSE on Held-Out Unseen LLM (↓)")
    axes[1].set_title("End-to-End Routing Regret With Onboarded LLM")
    axes[1].set_xlabel("Onboarding Samples (k)")
    axes[1].set_ylabel("Mean Utility Regret (↓)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = fig_dir / "onboarding_sample_efficiency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _plot_efficiency(eff_data: dict[str, Any], fig_dir: Path) -> str | None:
    rows = eff_data.get("rows", [])
    if not rows:
        return None
    methods = list(dict.fromkeys(r["method"] for r in rows))
    train_t = [float(np.mean([r["train_time_sec"] for r in rows if r["method"] == m])) for m in methods]
    inf_ms = [float(np.mean([r["router_inference_ms"] for r in rows if r["method"] == m])) for m in methods]
    qps = [float(np.mean([r["throughput_qps"] for r in rows if r["method"] == m])) for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    x = np.arange(len(methods))
    axes[0].bar(x, train_t, color="#4C72B0", alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=28, ha="right")
    axes[0].set_ylabel("Training Time (s)")
    axes[0].set_title("Total Training Time on CPU (↓)")

    axes[1].bar(x, inf_ms, color="#DD8452", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=28, ha="right")
    axes[1].set_ylabel("Router-Only Inference (ms / query)")
    axes[1].set_title("Router Latency Overhead per Query (↓)")
    for i, val in enumerate(qps):
        axes[1].text(i, inf_ms[i], f"{val:.0f} q/s", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    out = fig_dir / "computational_efficiency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def generate_all_plots(
    results_root: str | Path = "benchmarks/results",
    figures_dir: str | Path = "benchmarks/reports/figures",
) -> list[str]:
    root = Path(results_root)
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    status = validate_results_completeness(root)
    generated: list[str] = []

    if status["main"]["available"]:
        generated.extend(_plot_main_and_regret(status["main"]["data"], fdir))
    if status["ablations"]["available"]:
        p = _plot_ablations(status["ablations"]["data"], fdir)
        if p:
            generated.append(p)
    if status["calibration"]["available"]:
        p = _plot_calibration(status["calibration"]["data"], fdir)
        if p:
            generated.append(p)
    if status["generalization"]["available"]:
        p = _plot_generalization(status["generalization"]["data"], fdir)
        if p:
            generated.append(p)
    if status["onboarding"]["available"]:
        p = _plot_onboarding(status["onboarding"]["data"], fdir)
        if p:
            generated.append(p)
    if status["efficiency"]["available"]:
        p = _plot_efficiency(status["efficiency"]["data"], fdir)
        if p:
            generated.append(p)
    return generated


if __name__ == "__main__":
    paths = generate_all_plots()
    print(f"Generated {len(paths)} figures:")
    for p in paths:
        print(" -", p)
