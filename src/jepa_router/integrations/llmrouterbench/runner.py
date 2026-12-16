"""End-to-end LLMRouterBench benchmark runner comparing JEPA against official baselines."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from jepa_router.baselines import FrozenEmbeddingRegressionRouter, SupervisedTransformerRouter
from jepa_router.config import ProjectConfig
from jepa_router.data.schemas import DatasetSplits, RoutingDataset
from jepa_router.evaluation import (
    bootstrap_ci,
    compare_multiple_methods,
    compute_regret,
    matrix_meta_for_dataset,
)
from jepa_router.integrations.llmrouterbench.baselines import (
    AvengersProRouter,
    AvengersRouter,
    EmbedLLMMFRouter,
    FrugalGPTCascadeRouter,
    GraphRouterBaseline,
    LLMRouterBenchBestSingle,
    LLMRouterBenchRandom,
    RouterDCRouter,
)
from jepa_router.integrations.llmrouterbench.loader import (
    LLMRouterBenchDataConfig,
    estimate_preinvocation_costs_from_train,
    load_llmrouterbench_records,
    records_to_routing_dataset,
    split_llmrouterbench_dataset,
)
from jepa_router.integrations.llmrouterbench.metrics import (
    _extract_pareto_nondominated,
    compute_pareto_distance,
    evaluate_performance_cost_frontier,
    evaluate_performance_oriented,
)
from jepa_router.training import TrainingOrchestrator
from jepa_router.utils import get_git_revision, seed_everything


def _build_train_pool(pre_ds: RoutingDataset, sup_ds: RoutingDataset) -> RoutingDataset:
    """Combine pretrain and train_sup strictly on train side so all routers share train label budget."""
    return RoutingDataset(
        list(pre_ds.records) + list(sup_ds.records),
        registry=pre_ds.registry,
        split_name="train",
    )


def _train_jepa_for_lrb(
    splits_p: DatasetSplits,
    model_ids: list[str],
    *,
    variant: str,
    pretrain_epochs: int,
    stage2_steps: int,
    batch_size: int,
    seed: int,
) -> Any:
    cfg = ProjectConfig()
    cfg.seed = seed
    cfg.encoder.text_dim = splits_p.pretrain.records[0].query_embedding.shape[0]
    cfg.encoder.model_repr_type = "hybrid"
    cfg.jepa.predictor_type = "film"
    use_ema = True
    if variant == "JEPA-SIGReg":
        cfg.jepa.probabilistic_mode = "ensemble"
        cfg.jepa.ensemble_size = 3
        cfg.loss.regularizer = "sigreg"
        cfg.loss.ranking_loss_weight = 0.0
    elif variant == "JEPA-VICReg":
        cfg.jepa.probabilistic_mode = "ensemble"
        cfg.jepa.ensemble_size = 3
        cfg.loss.regularizer = "vicreg"
        cfg.loss.ranking_loss_weight = 0.25
    elif variant == "JEPA-NoEMA":
        cfg.jepa.probabilistic_mode = "gaussian"
        cfg.loss.regularizer = "sigreg"
        cfg.loss.ranking_loss_weight = 0.0
        use_ema = False
    else:
        raise ValueError(f"Unknown JEPA variant {variant!r}")
    cfg.validate()

    # Stage 1 pretrains on train-side unlabeled pretrain+train_sup logs (response embeddings only, never test/cal)
    # Wait: keep splits_p.pretrain vs splits_p.train_sup separated OR merge train side for Stage 2 supervision parity
    combined_train_sup = _build_train_pool(splits_p.pretrain, splits_p.train_sup)
    train_splits = copy.copy(splits_p)
    train_splits.train_sup = combined_train_sup

    bundle = TrainingOrchestrator(cfg).run(
        train_splits,
        model_ids,
        pretrain_epochs=pretrain_epochs,
        stage2_steps=stage2_steps,
        batch_size=batch_size,
        use_ema=use_ema,
    )
    return bundle


def run_llmrouterbench_experiment(
    config: dict[str, Any],
    *,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end LLMRouterBench integration benchmark across seeds and paradigms."""
    t_start = time.perf_counter()
    data_cfg = config["data"]
    eval_cfg = config["evaluation"]
    out_dir = Path(config.get("output_dir", "benchmarks/results/llmrouterbench"))
    reports_dir = Path(config.get("reports_dir", "benchmarks/reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in eval_cfg.get("seeds", [0, 1, 2])]
    pretrain_epochs = int(eval_cfg.get("pretrain_epochs", 8))
    stage2_steps = int(eval_cfg.get("stage2_steps", 180))
    batch_size = int(eval_cfg.get("batch_size", 64))
    max_q = data_cfg.get("max_queries_per_dataset")
    if fast:
        seeds = [seeds[0]]
        pretrain_epochs = min(pretrain_epochs, 2)
        stage2_steps = min(stage2_steps, 30)
        max_q = min(int(max_q or 60), 60)

    raw_records = load_llmrouterbench_records(
        data_cfg["results_dir"],
        datasets=data_cfg.get("datasets"),
        models=data_cfg.get("models"),
        splits=data_cfg.get("splits"),
    )
    full_ds = records_to_routing_dataset(
        raw_records,
        text_model_name=data_cfg.get("text_model_name", "BAAI/bge-base-en-v1.5"),
        text_dim=int(data_cfg.get("text_dim", 128)),
        allow_hashing_fallback=bool(data_cfg.get("allow_hashing_fallback", True)),
        max_queries_per_dataset=int(max_q) if max_q is not None else None,
        seed=int(data_cfg.get("seed", 42)),
    )
    model_ids = full_ds.registry.model_ids

    per_seed_records: list[dict[str, Any]] = []
    pooled_acc: dict[str, list[np.ndarray]] = {}
    frontier_seed0: dict[str, np.ndarray] = {}
    oracle_seed0_pt: tuple[float, float] | None = None
    best_single_seed0_pt: tuple[float, float] | None = None

    methods_order = [
        "Oracle",
        "JEPA-SIGReg",
        "JEPA-VICReg",
        "JEPA-NoEMA",
        "Avengers",
        "Avengers-Pro",
        "EmbedLLM-MF",
        "RouterDC",
        "GraphRouter",
        "FrugalGPT",
        "FrozenEmb-Ridge",
        "Sup-Transformer",
        "LRB-BestSingle",
        "LRB-Random",
    ]

    for seed in seeds:
        seed_everything(seed)
        splits_p, _ = split_llmrouterbench_dataset(
            full_ds,
            train_ratio=float(data_cfg.get("train_ratio", 0.70)),
            val_ratio=float(data_cfg.get("val_ratio", 0.10)),
            cal_ratio=float(data_cfg.get("cal_ratio", 0.10)),
            ood_datasets=data_cfg.get("ood_datasets", []),
            seed=seed,
        )
        train_pool = _build_train_pool(splits_p.pretrain, splits_p.train_sup)
        te_mat = splits_p.test.to_query_matrix(model_ids)
        te_meta = matrix_meta_for_dataset(splits_p.test, te_mat["query_ids"])
        te_texts = te_mat["query_texts"].tolist()

        # Pre-invocation cost priors computed strictly from train pool
        cost_prior_te, _ = estimate_preinvocation_costs_from_train(train_pool, splits_p.test, model_ids)

        q_true = np.nan_to_num(te_mat["quality"], nan=0.0)
        c_true = np.nan_to_num(te_mat["cost_usd"], nan=0.0)
        idx = np.arange(len(q_true))

        # Reference levels computed cleanly per seed
        rand_rtr = LLMRouterBenchRandom(seed=seed).fit(train_pool, model_ids)
        rand_q_hat = rand_rtr.predict_quality(te_mat["query_emb"])
        rand_chosen = rand_q_hat.argmax(axis=1)
        rand_acc = float(q_true[idx, rand_chosen].mean())

        best_rtr = LLMRouterBenchBestSingle().fit(train_pool, model_ids)
        best_q_hat = best_rtr.predict_quality(te_mat["query_emb"])
        best_col = int(best_q_hat[0].argmax())
        best_single_acc = float(q_true[:, best_col].mean())
        best_single_cost = float(c_true[:, best_col].mean())

        oracle_chosen = q_true.argmax(axis=1)
        oracle_acc = float(q_true[idx, oracle_chosen].mean())
        oracle_cost = float(c_true[idx, oracle_chosen].mean())

        # Fit JEPA variants
        method_outputs: dict[str, dict[str, Any]] = {}
        method_outputs["Oracle"] = {"q_hat": q_true, "c_hat": c_true}
        method_outputs["LRB-Random"] = {"q_hat": rand_q_hat, "c_hat": cost_prior_te}
        method_outputs["LRB-BestSingle"] = {"q_hat": best_q_hat, "c_hat": cost_prior_te}

        for j_name in ("JEPA-SIGReg", "JEPA-VICReg", "JEPA-NoEMA"):
            bundle = _train_jepa_for_lrb(
                splits_p,
                model_ids,
                variant=j_name,
                pretrain_epochs=pretrain_epochs,
                stage2_steps=stage2_steps,
                batch_size=batch_size,
                seed=seed,
            )
            batch = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
            method_outputs[j_name] = {
                "q_hat": batch.quality_mean,
                "c_hat": batch.pred_cost_usd,
            }

        # Fit official LLMRouterBench baselines + strong internal baselines
        av_pro = AvengersProRouter(seed=seed).fit(train_pool, model_ids)
        baseline_objs: list[Any] = [
            AvengersRouter(seed=seed),
            av_pro,
            EmbedLLMMFRouter(seed=seed, steps=stage2_steps),
            RouterDCRouter(seed=seed, steps=stage2_steps),
            GraphRouterBaseline(seed=seed, steps=stage2_steps),
            FrugalGPTCascadeRouter(seed=seed),
            FrozenEmbeddingRegressionRouter(),
            SupervisedTransformerRouter(steps=stage2_steps, seed=seed),
        ]
        name_map = {
            "Frozen Emb + Ridge": "FrozenEmb-Ridge",
            "Supervised Transformer": "Sup-Transformer",
        }
        for b in baseline_objs:
            b.fit(train_pool, model_ids)
            b_name = name_map.get(b.name, b.name)
            qh = b.predict_quality(te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta)
            entry: dict[str, Any] = {"q_hat": qh, "c_hat": cost_prior_te}
            if b_name == "Avengers-Pro":
                entry["custom_scores_fn"] = lambda pw, obj=b, emb=te_mat["query_emb"]: obj.predict_balance_scores(emb, perf_weight=pw)
            method_outputs[b_name] = entry

        # Evaluate Performance-Oriented & Performance-Cost frontiers
        seed_curves: dict[str, np.ndarray] = {}
        all_frontier_pts: list[np.ndarray] = []
        max_cost_seen = max(float(c_true.max()), 1e-6)

        for mname in methods_order:
            mo = method_outputs[mname]
            perf = evaluate_performance_oriented(
                mo["q_hat"],
                q_true,
                random_acc=rand_acc,
                best_single_acc=best_single_acc,
                oracle_acc=oracle_acc,
            )
            pooled_acc.setdefault(mname, []).append(perf["per_query_acc"])

            pc = evaluate_performance_cost_frontier(
                mo["q_hat"],
                q_true,
                mo["c_hat"],
                c_true,
                best_single_acc=best_single_acc,
                best_single_cost=best_single_cost,
                custom_scores_fn=mo.get("custom_scores_fn"),
            )
            seed_curves[mname] = pc["curve"]
            if mname != "Oracle":
                all_frontier_pts.append(pc["curve"])
            regret_val = compute_regret(mo["q_hat"], q_true, c_true, cost_hat=mo["c_hat"])

            per_seed_records.append({
                "seed": seed,
                "method": mname,
                "avg_acc": perf["avg_acc"],
                "gain_r_abs": perf["gain_r_abs"],
                "gain_r_rel": perf["gain_r_rel"],
                "gain_b_abs": perf["gain_b_abs"],
                "gain_b_rel": perf["gain_b_rel"],
                "gap_o": perf["gap_o"],
                "perf_gain_abs": pc["perf_gain_abs"],
                "perf_gain_rel": pc["perf_gain_rel"],
                "cost_save_rel": pc["cost_save_rel"],
                "regret": regret_val,
                "mean_cost_perf_mode": float(c_true[idx, perf["chosen"]].mean()),
                "n_test_queries": int(len(q_true)),
                "pareto_dist": float("nan"),  # populated after global frontier computed
            })

        global_front = _extract_pareto_nondominated(np.vstack(all_frontier_pts))
        mean_max_c = float(np.vstack(all_frontier_pts)[:, 0].max())
        for row in per_seed_records:
            if row["seed"] == seed:
                row["pareto_dist"] = compute_pareto_distance(
                    seed_curves[row["method"]], global_front, max_cost=mean_max_c
                )
        if seed == seeds[0]:
            frontier_seed0 = {k: v.tolist() for k, v in seed_curves.items()}
            oracle_seed0_pt = (oracle_cost, oracle_acc)
            best_single_seed0_pt = (best_single_cost, best_single_acc)

    # Multi-seed aggregation + paired Holm-Bonferroni comparison vs JEPA-SIGReg
    aggregated: dict[str, Any] = {}
    for mname in methods_order:
        rows = [r for r in per_seed_records if r["method"] == mname]
        agg_m: dict[str, Any] = {"n_seeds": len(rows)}
        for key in (
            "avg_acc",
            "gain_r_abs",
            "gain_b_abs",
            "gap_o",
            "perf_gain_abs",
            "pareto_dist",
            "regret",
            "mean_cost_perf_mode",
        ):
            vals = [float(r[key]) for r in rows if r[key] is not None and not math.isnan(float(r[key]))]
            if vals:
                agg_m[key] = bootstrap_ci(vals, n_bootstrap=500, seed=0)
        cs_vals = [float(r["cost_save_rel"]) for r in rows if r["cost_save_rel"] is not None]
        if cs_vals:
            agg_m["cost_save_rel"] = bootstrap_ci(cs_vals, n_bootstrap=500, seed=0)
        aggregated[mname] = agg_m

    pooled_arrays = {m: np.concatenate(arrs) for m, arrs in pooled_acc.items()}
    paired = compare_multiple_methods(pooled_arrays, "JEPA-SIGReg", correction="holm", seed=0)

    payload = {
        "benchmark": "LLMRouterBench",
        "datasets": sorted({r.task_category for r in full_ds.records}),
        "n_models": len(model_ids),
        "models": model_ids,
        "n_unique_queries": len(full_ds.unique_query_ids()),
        "n_records": len(full_ds),
        "seeds": seeds,
        "git_revision": get_git_revision(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": float(time.perf_counter() - t_start),
        "per_seed_records": per_seed_records,
        "aggregated": aggregated,
        "paired_vs_jepa_sigreg": paired,
        "frontier_seed0": frontier_seed0,
        "oracle_seed0_pt": oracle_seed0_pt,
        "best_single_seed0_pt": best_single_seed0_pt,
    }
    json_path = out_dir / "llmrouterbench_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Generate figures + report cleanly
    _plot_lrb_results(payload, reports_dir / "figures")
    _write_lrb_report(payload, reports_dir / "llmrouterbench_report.md")
    return payload


def _plot_lrb_results(payload: dict[str, Any], fig_dir: Path) -> None:
    agg = payload["aggregated"]
    methods = [m for m in agg if m not in {"Oracle", "LRB-Random"}]

    # 1. Performance-Oriented Comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(methods))
    accs = [agg[m]["avg_acc"]["mean"] for m in methods]
    stds = [agg[m]["avg_acc"]["std"] for m in methods]
    colors = ["#2b8cbe" if m.startswith("JEPA") else "#7f8c8d" for m in methods]
    ax.bar(x, accs, yerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.axhline(agg["LRB-BestSingle"]["avg_acc"]["mean"], ls="--", color="#e67e22", lw=1.4, label="LRB-BestSingle")
    ax.axhline(agg["Oracle"]["avg_acc"]["mean"], ls=":", color="#27ae60", lw=1.6, label="Oracle")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel("AvgAcc (↑ higher is better)")
    ax.set_title(f"LLMRouterBench Performance-Oriented Evaluation ({', '.join(payload['datasets'])})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "llmrouterbench_performance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Performance-Cost Frontier
    front = payload.get("frontier_seed0", {})
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    focus = ["JEPA-SIGReg", "JEPA-VICReg", "Avengers-Pro", "EmbedLLM-MF", "RouterDC", "GraphRouter", "FrugalGPT", "FrozenEmb-Ridge", "Sup-Transformer"]
    for m in focus:
        if m in front:
            pts = np.asarray(front[m], dtype=np.float64)
            order = np.argsort(pts[:, 0])
            lw = 2.5 if m == "JEPA-SIGReg" else 1.5
            ax.plot(pts[order, 0] * 1000.0, pts[order, 1], lw=lw, marker="o", ms=3, label=m)
    bs = payload.get("best_single_seed0_pt")
    if bs:
        ax.scatter([bs[0] * 1000.0], [bs[1]], s=90, marker="*", color="black", zorder=10, label="Best Single")
    ax.set_xlabel("Mean Cost ($ per 1,000 queries)")
    ax.set_ylabel("Test Accuracy (AvgAcc)")
    ax.set_title("LLMRouterBench Performance–Cost Pareto Frontier (Seed 0)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "llmrouterbench_pareto.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _write_lrb_report(payload: dict[str, Any], path: Path) -> None:
    agg = payload["aggregated"]
    paired = payload["paired_vs_jepa_sigreg"]
    lines = [
        "# JEPA-LLM-Router on Official LLMRouterBench (`arXiv:2601.07206`)",
        "",
        f"- **Completed UTC:** `{payload['completed_utc']}` | **Git:** `{payload['git_revision']}` | **Wall Time:** `{payload['wall_time_sec']:.1f}s`",
        f"- **Datasets:** `{', '.join(payload['datasets'])}` | **Models:** `{payload['n_models']}` common LLMs | **Unique Queries:** `{payload['n_unique_queries']}` (`{payload['n_records']}` pairs)",
        f"- **Seeds:** `{payload['seeds']}` | **Leakage Guard:** Prompt-group & dataset-stratified splits; `pretrain`-only scalers; pre-invocation predicted costs.",
        "",
        "## 1. Performance-Oriented Setting",
        "",
        "| Method | AvgAcc (↑) | Gain@R (↑) | Gain@B (↑) | Gap@O (↓) | Holm p-adj (vs JEPA-SIGReg) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, st in agg.items():
        acc = st["avg_acc"]
        gr = st["gain_r_abs"]
        gb = st["gain_b_abs"]
        go = st["gap_o"]
        if m == "JEPA-SIGReg":
            p_str = "ref"
        elif m in paired:
            p_str = f"p={paired[m]['wilcoxon_pvalue_adj']:.2e} (d={paired[m]['cohens_d']:+.2f})"
        else:
            p_str = "N/A"
        lines.append(
            f"| `{m}` | {acc['mean']:.4f} ± {acc['std']:.4f} | {gr['mean']:+.4f} | {gb['mean']:+.4f} "
            f"| {go['mean']:.4f} | {p_str} |"
        )

    lines.extend([
        "",
        "## 2. Performance–Cost Trade-Off Setting",
        "",
        "| Method | PerfGain vs BestSingle (↑) | CostSave vs BestSingle (↑) | ParetoDist (↓) | Utility Regret (↓) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for m, st in agg.items():
        pg = st["perf_gain_abs"]["mean"]
        cs = f"{100.0 * st['cost_save_rel']['mean']:.1f}%" if "cost_save_rel" in st else "N/A (below BestSingle)"
        pd_v = st.get("pareto_dist", {}).get("mean", float("nan"))
        reg = st["regret"]["mean"]
        lines.append(f"| `{m}` | {pg:+.4f} | {cs} | {pd_v:.4f} | {reg:.4f} |")

    lines.extend([
        "",
        "## Visualizations",
        "",
        "![LLMRouterBench Performance](figures/llmrouterbench_performance.png)",
        "",
        "![LLMRouterBench Pareto](figures/llmrouterbench_pareto.png)",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
