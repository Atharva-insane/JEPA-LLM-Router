"""Master benchmark runner for Phases 4 & 5: main, ablations, generalization, calibration, onboarding, efficiency."""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.experiment import ExperimentConfig  # noqa: E402
from experiments.pipeline import ExperimentPipeline, _apply_jepa_variant, _estimate_preinvocation_cost_latency, _per_query_regret  # noqa: E402
from jepa_router.baselines import (  # noqa: E402
    CheapestRouter,
    FrozenEmbeddingRegressionRouter,
    SupervisedMLPRouter,
    SupervisedTransformerRouter,
    XGBoostRouter,
)
from jepa_router.config import ProjectConfig, RoutingConfig  # noqa: E402
from jepa_router.data import (  # noqa: E402
    DatasetPreprocessor,
    DatasetSplits,
    SyntheticWorldGenerator,
    create_splits,
)
from jepa_router.decision import DecisionEngine  # noqa: E402
from jepa_router.evaluation import (  # noqa: E402
    DEFAULT_PARETO_USD_LAMBDAS,
    bootstrap_ci,
    compare_multiple_methods,
    compute_pareto_curve,
    compute_ranking_metrics,
    compute_regret,
    evaluate_router_predictions,
    matrix_meta_for_dataset,
)
from jepa_router.onboarding import onboard_new_model  # noqa: E402
from jepa_router.training import TrainingOrchestrator  # noqa: E402
from jepa_router.uncertainty import (  # noqa: E402
    brier_score,
    conformal_coverage_and_width,
    expected_calibration_error,
    ood_detection_metrics,
    selective_risk_coverage_aurc,
)
from jepa_router.utils import (  # noqa: E402
    compute_config_fingerprint,
    get_git_revision,
    seed_everything,
)

CONFIG_DIR = REPO_ROOT / "benchmarks" / "configs"


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _maybe_fast(cfg: dict[str, Any], fast: bool) -> dict[str, Any]:
    if not fast:
        return cfg
    out = copy.deepcopy(cfg)
    out["seeds"] = [0]
    out["n_queries"] = min(int(out.get("n_queries", 120)), 120)
    if "eval_n_queries" in out:
        out["eval_n_queries"] = min(int(out["eval_n_queries"]), 80)
    out["pretrain_epochs"] = min(int(out.get("pretrain_epochs", 4)), 3)
    out["stage2_steps"] = min(int(out.get("stage2_steps", 40)), 40)
    if "onboarding_steps" in out:
        out["onboarding_steps"] = min(int(out["onboarding_steps"]), 30)
    if "sample_budgets" in out:
        out["sample_budgets"] = [5, 15]
    if "worlds" in out and len(out["worlds"]) > 2:
        out["worlds"] = out["worlds"][:2]
    return out


def _category_breakdown_from_raw(
    raw_npz_path: Path,
    eval_ds: Any,
    seen_ids: list[str],
) -> dict[str, dict[str, float]]:
    raw = np.load(raw_npz_path)
    mat = eval_ds.to_query_matrix(seen_ids)
    tasks = mat["tasks"]
    q_hat = raw["q_hat"]
    q_true = raw["q_true"]
    cost_hat = raw["cost_hat"]
    cost_usd = raw["cost_usd"]
    pq_regret = _per_query_regret(q_hat, q_true, cost_usd, cost_hat)
    chosen = raw["chosen_idx"]
    idx = np.arange(len(q_true))
    realized_q = q_true[idx, chosen]

    out: dict[str, dict[str, float]] = {}
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        if mask.any():
            out[str(task)] = {
                "mean_quality": float(realized_q[mask].mean()),
                "mean_regret": float(pq_regret[mask].mean()),
                "n_queries": int(mask.sum()),
            }
    return out


def run_main_suite(fast: bool = False) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "main_benchmark.yaml"), fast)
    out_dir = REPO_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    world_reports: dict[str, Any] = {}
    pareto_curves: dict[str, dict[str, list[list[float]]]] = {}
    category_breakdown: dict[str, dict[str, Any]] = {}

    for world_id in cfg["worlds"]:
        exp_cfg = ExperimentConfig(
            experiment_name=f"main_{world_id}",
            hypothesis=cfg["hypothesis"],
            dataset_world=world_id,
            n_queries=int(cfg["n_queries"]),
            seeds=[int(s) for s in cfg["seeds"]],
            split_strategy=cfg.get("split_strategy", "group"),
            methods=list(cfg["methods"]),
            jepa_config=cfg.get("jepa_config", {}),
            pretrain_epochs=int(cfg["pretrain_epochs"]),
            stage2_steps=int(cfg["stage2_steps"]),
            batch_size=int(cfg["batch_size"]),
            reference_method=cfg["reference_method"],
            correction_method=cfg["correction_method"],
            confirmatory=bool(cfg.get("confirmatory", True)),
            output_dir=str(out_dir / "runs"),
            save_raw_predictions=True,
            save_checkpoints=True,
        )
        rep = ExperimentPipeline(exp_cfg).run()
        world_reports[world_id] = str(out_dir / "runs" / exp_cfg.experiment_name / "experiment_report.json")

        # Reconstruct Pareto curve & per-category breakdown on seed 0 strictly from saved raw predictions
        seed0 = int(cfg["seeds"][0])
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        raw_ds = gen.generate(int(cfg["n_queries"]), seed=seed0, only_models=seen_ids)
        splits = create_splits(raw_ds, strategy="group", seed=seed0)
        prep = DatasetPreprocessor().fit(splits.pretrain)
        te_ds = prep.transform(splits.test)

        pareto_curves[world_id] = {}
        category_breakdown[world_id] = {}
        for m in cfg["methods"]:
            raw_path = Path(rep.raw_predictions_paths[f"{m}_seed{seed0}"])
            raw = np.load(raw_path)
            curve = compute_pareto_curve(
                raw["q_hat"],
                raw["q_true"],
                raw["cost_usd"],
                lambdas=DEFAULT_PARETO_USD_LAMBDAS,
                cost_hat=raw["cost_hat"],
            )
            pareto_curves[world_id][m] = curve.tolist()
            if m in {"jepa", "frozen_ridge", "supervised_transformer", "supervised_same_arch", "strongest", "cheapest"}:
                category_breakdown[world_id][m] = _category_breakdown_from_raw(raw_path, te_ds, seen_ids)

    payload = {
        "suite": "main",
        "config": cfg,
        "git_revision": get_git_revision(),
        "world_reports": world_reports,
        "pareto_curves": pareto_curves,
        "category_breakdown": category_breakdown,
    }
    (out_dir / "main_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_suite(fast: bool = False) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "ablation.yaml"), fast)
    out_dir = REPO_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    world_reports: dict[str, str] = {}
    for world_id in cfg["worlds"]:
        exp_cfg = ExperimentConfig(
            experiment_name=f"ablation_{world_id}",
            hypothesis=cfg["hypothesis"],
            dataset_world=world_id,
            n_queries=int(cfg["n_queries"]),
            seeds=[int(s) for s in cfg["seeds"]],
            split_strategy=cfg.get("split_strategy", "group"),
            methods=list(cfg["methods"]),
            jepa_config=cfg.get("jepa_config", {}),
            pretrain_epochs=int(cfg["pretrain_epochs"]),
            stage2_steps=int(cfg["stage2_steps"]),
            batch_size=int(cfg["batch_size"]),
            reference_method=cfg["reference_method"],
            correction_method=cfg["correction_method"],
            confirmatory=False,
            output_dir=str(out_dir / "runs"),
            save_raw_predictions=True,
            save_checkpoints=False,
        )
        ExperimentPipeline(exp_cfg).run()
        world_reports[world_id] = str(out_dir / "runs" / exp_cfg.experiment_name / "experiment_report.json")

    payload = {
        "suite": "ablations",
        "config": cfg,
        "git_revision": get_git_revision(),
        "world_reports": world_reports,
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_generalization_suite(fast: bool = False) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "generalization.yaml"), fast)
    out_dir = REPO_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    from experiments.results import BenchmarkResult, ExperimentReport

    condition_reports: dict[str, str] = {}
    group_conditions = [c for c in cfg["conditions"] if c["split_strategy"] == "group"]
    other_conditions = [c for c in cfg["conditions"] if c["split_strategy"] != "group"]

    # Non-group split strategies (e.g., temporal_split) run dedicated ExperimentPipeline
    for world_id in cfg["worlds"]:
        for cond in other_conditions:
            cname = f"{world_id}__{cond['name']}"
            exp_cfg = ExperimentConfig(
                experiment_name=cname,
                hypothesis=cfg["hypothesis"],
                dataset_world=world_id,
                n_queries=int(cfg["n_queries"]),
                eval_n_queries=int(cfg.get("eval_n_queries", 180)),
                seeds=[int(s) for s in cfg["seeds"]],
                split_strategy=cond["split_strategy"],
                eval_regime=cond["eval_regime"],
                methods=list(cfg["methods"]),
                jepa_config=cfg.get("jepa_config", {}),
                pretrain_epochs=int(cfg["pretrain_epochs"]),
                stage2_steps=int(cfg["stage2_steps"]),
                batch_size=int(cfg["batch_size"]),
                reference_method=cfg["reference_method"],
                correction_method=cfg["correction_method"],
                confirmatory=bool(cfg.get("confirmatory", True)),
                output_dir=str(out_dir / "runs"),
                save_raw_predictions=True,
                save_checkpoints=False,
            )
            ExperimentPipeline(exp_cfg).run()
            condition_reports[cname] = str(out_dir / "runs" / cname / "experiment_report.json")

        # Train once per (world, seed) on group split, then evaluate identically across iid & shift regimes
        if group_conditions:
            cond_results: dict[str, list[BenchmarkResult]] = {c["name"]: [] for c in group_conditions}
            cond_raw: dict[str, dict[str, str]] = {c["name"]: {} for c in group_conditions}
            gen = SyntheticWorldGenerator(world_id)
            seen_ids = gen.registry.seen_model_ids

            for seed in cfg["seeds"]:
                seed = int(seed)
                seed_everything(seed)
                raw_ds = gen.generate(int(cfg["n_queries"]), seed=seed, only_models=seen_ids)
                splits = create_splits(raw_ds, strategy="group", seed=seed)
                prep = DatasetPreprocessor().fit(splits.pretrain)
                splits_p = DatasetSplits(
                    pretrain=prep.transform(splits.pretrain),
                    train_sup=prep.transform(splits.train_sup),
                    val=prep.transform(splits.val),
                    cal=prep.transform(splits.cal),
                    test=prep.transform(splits.test),
                    manifest=splits.manifest,
                )

                # Fit each method once on identical training splits
                base_cfg = ProjectConfig()
                base_cfg.data.synthetic_world = world_id
                base_cfg.jepa.predictor_type = cfg.get("jepa_config", {}).get("jepa", {}).get("predictor_type", "film")
                base_cfg.jepa.probabilistic_mode = cfg.get("jepa_config", {}).get("jepa", {}).get("probabilistic_mode", "gaussian")

                pipe_dummy = ExperimentPipeline(
                    ExperimentConfig(
                        experiment_name=f"{world_id}__group",
                        dataset_world=world_id,
                        pretrain_epochs=int(cfg["pretrain_epochs"]),
                        stage2_steps=int(cfg["stage2_steps"]),
                        batch_size=int(cfg["batch_size"]),
                    )
                )
                fitted_models: dict[str, Any] = {}
                for method in cfg["methods"]:
                    if method == "jepa":
                        fitted_models[method] = TrainingOrchestrator(base_cfg).run(
                            splits_p,
                            seen_ids,
                            pretrain_epochs=int(cfg["pretrain_epochs"]),
                            stage2_steps=int(cfg["stage2_steps"]),
                            batch_size=int(cfg["batch_size"]),
                        )
                    else:
                        fitted_models[method] = pipe_dummy._fit_baseline(
                            method, seed, splits_p, splits_p.train_sup, seen_ids
                        )

                for cond in group_conditions:
                    reg = cond["eval_regime"]
                    cname = f"{world_id}__{cond['name']}"
                    eval_ds = (
                        splits_p.test
                        if reg == "iid"
                        else prep.transform(
                            gen.generate(
                                int(cfg.get("eval_n_queries", 180)),
                                seed=10000 + seed,
                                regime=reg,
                                only_models=seen_ids,
                            )
                        )
                    )
                    te_mat = eval_ds.to_query_matrix(seen_ids)
                    te_meta = matrix_meta_for_dataset(eval_ds, te_mat["query_ids"])
                    te_texts = te_mat["query_texts"].tolist()
                    cost_prior_te, lat_prior_te = _estimate_preinvocation_cost_latency(
                        gen.registry, splits_p.train_sup, eval_ds, seen_ids
                    )

                    for method in cfg["methods"]:
                        obj = fitted_models[method]
                        if method == "jepa":
                            batch = obj.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
                            q_hat = batch.quality_mean
                            c_hat, l_hat = batch.pred_cost_usd, batch.pred_latency_ms
                        else:
                            q_hat = obj.predict_quality(te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta)
                            c_hat, l_hat = cost_prior_te, lat_prior_te
                        m = evaluate_router_predictions(
                            q_hat,
                            te_mat["quality"],
                            te_mat["cost_usd"],
                            te_mat["latency_ms"],
                            cost_hat=c_hat,
                            latency_hat=l_hat,
                        )
                        cond_results[cond["name"]].append(
                            BenchmarkResult(
                                experiment_name=cname,
                                method=method,
                                dataset=world_id,
                                seed=seed,
                                quality=float(m["mean_quality"]),
                                regret=float(m["regret"]),
                                cost=float(m["mean_cost_usd"]),
                                latency=float(m["mean_latency_ms"]),
                                selection_accuracy=float(m["top1_acc"]),
                                calibration_error=float(m["ece"]),
                                rmse=float(m["rmse"]),
                                kendall_tau=float(m["kendall_tau"]),
                                regime=reg,
                                split_strategy="group",
                                checkpoint_hash="shared_group_model",
                                config_hash=compute_config_fingerprint(cfg),
                                dataset_fingerprint=eval_ds.fingerprint,
                                git_revision=get_git_revision(),
                                confirmatory=bool(cfg.get("confirmatory", True)),
                            )
                        )

            for cond in group_conditions:
                cname = f"{world_id}__{cond['name']}"
                c_res = cond_results[cond["name"]]
                agg: dict[str, Any] = {}
                for method in cfg["methods"]:
                    m_rows = [r for r in c_res if r.method == method]
                    agg[method] = {
                        mf: bootstrap_ci([float(getattr(r, mf)) for r in m_rows], n_bootstrap=500, seed=0)
                        for mf in ("quality", "regret", "cost", "latency", "selection_accuracy", "calibration_error")
                    }
                rep_obj = ExperimentReport(
                    experiment_name=cname,
                    hypothesis=cfg["hypothesis"],
                    config_hash=compute_config_fingerprint(cfg),
                    git_revision=get_git_revision(),
                    confirmatory=bool(cfg.get("confirmatory", True)),
                    config=cfg,
                    results=c_res,
                    aggregated=agg,
                    raw_predictions_paths=cond_raw[cond["name"]],
                )
                rep_path = out_dir / "runs" / cname / "experiment_report.json"
                rep_obj.save_json(rep_path)
                condition_reports[cname] = str(rep_path)

    payload = {
        "suite": "generalization",
        "config": cfg,
        "git_revision": get_git_revision(),
        "condition_reports": condition_reports,
    }
    (out_dir / "generalization_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _reliability_bins(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for i in range(n_bins):
        mask = (yp >= edges[i]) & (yp <= edges[i + 1] if i == n_bins - 1 else yp < edges[i + 1])
        if mask.any():
            confs.append(float(yp[mask].mean()))
            accs.append(float(yt[mask].mean()))
            counts.append(int(mask.sum()))
        else:
            mid = float(0.5 * (edges[i] + edges[i + 1]))
            confs.append(mid)
            accs.append(float("nan"))
            counts.append(0)
    return {"bin_confidence": confs, "bin_accuracy": accs, "bin_counts": counts}


def run_calibration_suite(fast: bool = False, output_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "calibration.yaml"), fast)
    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    reliability_data: dict[str, Any] = {}
    risk_utility_rows: list[dict[str, Any]] = []

    for world_id in cfg["worlds"]:
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        for seed in cfg["seeds"]:
            seed = int(seed)
            seed_everything(seed)
            raw_ds = gen.generate(int(cfg["n_queries"]), seed=seed, only_models=seen_ids)
            splits = create_splits(raw_ds, strategy="group", seed=seed)
            prep = DatasetPreprocessor().fit(splits.pretrain)
            splits_p = DatasetSplits(
                pretrain=prep.transform(splits.pretrain),
                train_sup=prep.transform(splits.train_sup),
                val=prep.transform(splits.val),
                cal=prep.transform(splits.cal),
                test=prep.transform(splits.test),
                manifest=splits.manifest,
            )

            eval_datasets = {"iid": splits_p.test}
            for reg in cfg["eval_regimes"]:
                if reg != "iid":
                    eval_datasets[reg] = prep.transform(
                        gen.generate(max(100, int(cfg["n_queries"]) // 2), seed=8000 + seed, regime=reg, only_models=seen_ids)
                    )

            for variant in cfg["variants"]:
                base = ProjectConfig()
                base.data.synthetic_world = world_id
                base.uncertainty.conformal_alpha = float(cfg["conformal_alpha"])
                base.uncertainty.failure_threshold = float(cfg["failure_threshold"])
                jcfg, use_ema, _ = _apply_jepa_variant(base, variant)
                bundle = TrainingOrchestrator(jcfg).run(
                    splits_p,
                    seen_ids,
                    pretrain_epochs=int(cfg["pretrain_epochs"]),
                    stage2_steps=int(cfg["stage2_steps"]),
                    batch_size=int(cfg["batch_size"]),
                    use_ema=use_ema,
                )

                iid_mat = eval_datasets["iid"].to_query_matrix(seen_ids)
                iid_meta = matrix_meta_for_dataset(eval_datasets["iid"], iid_mat["query_ids"])
                iid_pred = bundle.router.predict_all_models(iid_mat["query_emb"], query_meta=iid_meta)
                iid_unc = bundle.calibration.decomposer.decompose(iid_pred, query_emb=iid_mat["query_emb"])

                for reg_name, eds in eval_datasets.items():
                    mat = eds.to_query_matrix(seen_ids)
                    meta = matrix_meta_for_dataset(eds, mat["query_ids"])
                    pred = bundle.router.predict_all_models(mat["query_emb"], query_meta=meta)
                    unc = bundle.calibration.decomposer.decompose(pred, query_emb=mat["query_emb"])
                    unc = bundle.calibration.failure_calibrator.annotate(
                        pred.quality_mean, unc, bundle.calibration.conformal
                    )
                    lcb, ucb = unc.quality_lcb, unc.quality_ucb
                    cov_w = conformal_coverage_and_width(mat["quality"], lcb, ucb)
                    ece = expected_calibration_error(mat["quality"], pred.quality_mean)
                    brier = brier_score(mat["quality"], pred.quality_mean)

                    # Gaussian NLL against predicted quality std
                    var = np.maximum(unc.total_std ** 2, 1e-4)
                    nll = float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((mat["quality"] - pred.quality_mean) ** 2) / var))

                    abs_err = np.abs(mat["quality"] - pred.quality_mean)
                    aurc_risk = selective_risk_coverage_aurc(abs_err, unc.total_std)
                    jepa_err = unc.ood  # OOD/latent mismatch score
                    aurc_jepa_ood = selective_risk_coverage_aurc(abs_err, np.sqrt(np.maximum(pred.latent_alea_var, 1e-8)))

                    ood_auroc = float("nan")
                    if reg_name == "ood_shift":
                        ood_auroc = float(ood_detection_metrics(iid_unc.ood_query, unc.ood_query)["auroc"])

                    rows.append({
                        "world": world_id,
                        "seed": seed,
                        "variant": variant,
                        "regime": reg_name,
                        "ece": ece,
                        "brier": brier,
                        "nll": nll,
                        "conformal_coverage": cov_w["coverage"],
                        "conformal_width": cov_w["mean_width"],
                        "aurc_total_std": aurc_risk,
                        "aurc_latent_var": aurc_jepa_ood,
                        "ood_auroc": ood_auroc,
                    })

                    if seed == int(cfg["seeds"][0]) and reg_name == "iid" and world_id == cfg["worlds"][0]:
                        reliability_data[variant] = _reliability_bins(mat["quality"], pred.quality_mean)

                    if reg_name in {"iid", "ood_shift"}:
                        for rw in cfg["risk_weights"]:
                            rw = float(rw)
                            reg_rw = compute_regret(
                                pred.quality_mean,
                                mat["quality"],
                                mat["cost_usd"],
                                cost_hat=pred.pred_cost_usd,
                                risk_penalty=unc.total_std,
                                risk_weight=rw,
                            )
                            risk_utility_rows.append({
                                "world": world_id,
                                "seed": seed,
                                "variant": variant,
                                "regime": reg_name,
                                "risk_weight": rw,
                                "regret": reg_rw,
                            })

    payload = {
        "suite": "calibration",
        "config": cfg,
        "git_revision": get_git_revision(),
        "rows": rows,
        "reliability_diagrams": reliability_data,
        "risk_aware_routing": risk_utility_rows,
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_onboarding_suite(fast: bool = False, output_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "onboarding.yaml"), fast)
    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for world_id in cfg["worlds"]:
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        unseen_ids = gen.registry.unseen_model_ids
        if not unseen_ids:
            continue
        target_unseen = unseen_ids[0]
        new_spec = gen.registry.get(target_unseen)
        all_eval_ids = seen_ids + [target_unseen]

        for seed in cfg["seeds"]:
            seed = int(seed)
            seed_everything(seed)
            raw_seen = gen.generate(int(cfg["n_queries"]), seed=seed, only_models=seen_ids)
            splits = create_splits(raw_seen, strategy="group", seed=seed)
            prep = DatasetPreprocessor().fit(splits.pretrain)
            splits_p = DatasetSplits(
                pretrain=prep.transform(splits.pretrain),
                train_sup=prep.transform(splits.train_sup),
                val=prep.transform(splits.val),
                cal=prep.transform(splits.cal),
                test=prep.transform(splits.test),
                manifest=splits.manifest,
            )

            proj_cfg = ProjectConfig()
            proj_cfg.data.synthetic_world = world_id
            proj_cfg.jepa.probabilistic_mode = "gaussian"
            bundle = TrainingOrchestrator(proj_cfg).run(
                splits_p,
                seen_ids,
                pretrain_epochs=int(cfg["pretrain_epochs"]),
                stage2_steps=int(cfg["stage2_steps"]),
                batch_size=64,
            )

            onb_train_pool = prep.transform(
                gen.generate(max(80, max(cfg["sample_budgets"]) + 10), seed=2000 + seed, include_unseen_models=True)
            )
            onb_train_pool = onb_train_pool.filter_models([target_unseen])
            onb_test_raw = gen.generate(120, seed=3000 + seed, include_unseen_models=True)
            onb_test_ds = prep.transform(
                onb_test_raw.filter_models(all_eval_ids)
            )
            test_mat = onb_test_ds.to_query_matrix(all_eval_ids)
            test_meta = matrix_meta_for_dataset(onb_test_ds, test_mat["query_ids"])
            unseen_qids = onb_train_pool.unique_query_ids()

            for strat in cfg["strategies"]:
                mode = strat["mode"]
                atype = strat["adapter_type"]
                label = strat["label"]
                budgets = [0] if mode == "zero_shot" else [int(b) for b in cfg["sample_budgets"]]
                for k in budgets:
                    sub_train = None
                    if mode != "zero_shot":
                        chosen_q = set(unseen_qids[:k])
                        sub_train = onb_train_pool.subset(
                            [i for i, r in enumerate(onb_train_pool.records) if r.query_id in chosen_q],
                            split_name="train_sup",
                        )
                    adapted = onboard_new_model(
                        bundle.router,
                        new_spec,
                        mode=mode,
                        adapter_type=atype,
                        onboard_train_ds=sub_train,
                        onboard_test_ds=onb_test_ds,
                        steps=int(cfg["onboarding_steps"]),
                        seed=seed,
                    )
                    pred = adapted.predict_all_models(test_mat["query_emb"], query_meta=test_meta)
                    q_pred_new = pred.quality_mean[:, -1]
                    q_true_new = test_mat["quality"][:, -1]
                    rmse_new = float(np.sqrt(np.mean((q_true_new - q_pred_new) ** 2)))
                    rank_m = compute_ranking_metrics(pred.quality_mean, test_mat["quality"])
                    regret_all = compute_regret(
                        pred.quality_mean,
                        test_mat["quality"],
                        test_mat["cost_usd"],
                        cost_hat=pred.pred_cost_usd,
                    )
                    rows.append({
                        "world": world_id,
                        "seed": seed,
                        "unseen_model": target_unseen,
                        "strategy": label,
                        "mode": mode,
                        "adapter_type": atype,
                        "budget_k": k,
                        "rmse_unseen": rmse_new,
                        "kendall_tau": rank_m["kendall_tau"],
                        "pairwise_acc": rank_m["pairwise_acc"],
                        "regret": regret_all,
                    })

    payload = {
        "suite": "onboarding",
        "config": cfg,
        "git_revision": get_git_revision(),
        "rows": rows,
    }
    (out_dir / "onboarding_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_efficiency_suite(fast: bool = False, output_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = _maybe_fast(_load_yaml(CONFIG_DIR / "efficiency.yaml"), fast)
    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    world_id = cfg["dataset_world"]
    n_rep = max(1, int(cfg.get("n_inference_repeats", 3)))

    rows: list[dict[str, Any]] = []
    for seed in cfg["seeds"]:
        seed = int(seed)
        seed_everything(seed)
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids
        raw_ds = gen.generate(int(cfg["n_queries"]), seed=seed, only_models=seen_ids)
        splits = create_splits(raw_ds, strategy="group", seed=seed)
        prep = DatasetPreprocessor().fit(splits.pretrain)
        splits_p = DatasetSplits(
            pretrain=prep.transform(splits.pretrain),
            train_sup=prep.transform(splits.train_sup),
            val=prep.transform(splits.val),
            cal=prep.transform(splits.cal),
            test=prep.transform(splits.test),
            manifest=splits.manifest,
        )
        te_mat = splits_p.test.to_query_matrix(seen_ids)
        te_meta = matrix_meta_for_dataset(splits_p.test, te_mat["query_ids"])
        te_texts = te_mat["query_texts"].tolist()
        mean_llm_latency_ms = float(np.nanmean(te_mat["latency_ms"]))
        n_q = len(te_texts)

        for method in cfg["methods"]:
            base = ProjectConfig()
            base.data.synthetic_world = world_id

            tracemalloc.start()
            t0 = time.perf_counter()
            if method.startswith("jepa"):
                jcfg, use_ema, _ = _apply_jepa_variant(base, method)
                ckpt_dir = out_dir / "ckpts" / method
                bundle = TrainingOrchestrator(jcfg).run(
                    splits_p,
                    seen_ids,
                    pretrain_epochs=int(cfg["pretrain_epochs"]),
                    stage2_steps=int(cfg["stage2_steps"]),
                    batch_size=int(cfg["batch_size"]),
                    use_ema=use_ema,
                    checkpoint_dir=ckpt_dir,
                )
                train_time = time.perf_counter() - t0
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                param_count = int(sum(p.numel() for p in bundle.router.parameters()))
                ckpt_bytes = int(bundle.checkpoint_path.stat().st_size) if bundle.checkpoint_path else 0

                # Warmup + repeated timing
                _ = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
                t_inf0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
                total_inf_s = (time.perf_counter() - t_inf0) / n_rep
            else:
                if method == "supervised_transformer":
                    mdl = SupervisedTransformerRouter(steps=int(cfg["stage2_steps"]), seed=seed).fit(splits_p.train_sup, seen_ids)
                elif method == "supervised_mlp":
                    mdl = SupervisedMLPRouter(steps=int(cfg["stage2_steps"]), seed=seed).fit(splits_p.train_sup, seen_ids)
                elif method == "frozen_ridge":
                    mdl = FrozenEmbeddingRegressionRouter().fit(splits_p.train_sup, seen_ids)
                elif method == "xgboost":
                    mdl = XGBoostRouter(seed=seed).fit(splits_p.train_sup, seen_ids)
                elif method == "cheapest":
                    mdl = CheapestRouter().fit(splits_p.train_sup, seen_ids)
                else:
                    raise ValueError(f"Unsupported efficiency method {method!r}")
                train_time = time.perf_counter() - t0
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                param_count = int(sum(p.numel() for p in mdl.parameters())) if hasattr(mdl, "parameters") else 0
                ckpt_p = out_dir / "ckpts" / f"{method}_seed{seed}.pkl"
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                ckpt_p.write_bytes(pickle.dumps(mdl))
                ckpt_bytes = int(ckpt_p.stat().st_size)

                _ = mdl.predict_quality(te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta)
                t_inf0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = mdl.predict_quality(te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta)
                total_inf_s = (time.perf_counter() - t_inf0) / n_rep

            router_ms = (total_inf_s * 1000.0) / max(1, n_q)
            qps = n_q / max(total_inf_s, 1e-9)
            rows.append({
                "world": world_id,
                "seed": seed,
                "method": method,
                "train_time_sec": float(train_time),
                "router_inference_ms": float(router_ms),
                "mean_llm_latency_ms": float(mean_llm_latency_ms),
                "router_overhead_pct": float(100.0 * router_ms / max(router_ms + mean_llm_latency_ms, 1e-6)),
                "throughput_qps": float(qps),
                "peak_train_memory_mb": float(peak_bytes / (1024.0 * 1024.0)),
                "param_count": param_count,
                "checkpoint_kb": float(ckpt_bytes / 1024.0),
            })

    payload = {
        "suite": "efficiency",
        "config": cfg,
        "git_revision": get_git_revision(),
        "rows": rows,
    }
    (out_dir / "efficiency_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


SUITES = {
    "main": run_main_suite,
    "ablations": run_ablation_suite,
    "generalization": run_generalization_suite,
    "calibration": run_calibration_suite,
    "onboarding": run_onboarding_suite,
    "efficiency": run_efficiency_suite,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run JEPA-LLM-Router benchmark suites.")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=list(SUITES.keys()) + ["all"],
        help="Which benchmark suite to run.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller seed/query budget for fast CI verification.",
    )
    args = parser.parse_args(argv)

    to_run = list(SUITES.keys()) if args.suite == "all" else [args.suite]
    for name in to_run:
        print(f"=== Running benchmark suite: {name} (fast={args.fast}) ===", flush=True)
        t0 = time.perf_counter()
        SUITES[name](fast=args.fast)
        print(f"=== Finished {name} in {time.perf_counter() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
