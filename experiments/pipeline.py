"""Unified ExperimentPipeline separating experiment specs from execution logic."""

from __future__ import annotations

import copy
import hashlib
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.experiment import ExperimentConfig
from experiments.results import BenchmarkResult, ExperimentReport
from jepa_router.baselines import (
    CheapestRouter,
    FrozenEmbeddingRegressionRouter,
    KNNRouter,
    LogisticRegressionRouter,
    OrdinaryLatentRegressionRouter,
    RandomRouter,
    RuleBasedRouter,
    StrongestRouter,
    SupervisedMLPRouter,
    SupervisedSameArchRouter,
    SupervisedTransformerRouter,
    XGBoostRouter,
)
from jepa_router.config import ProjectConfig, RoutingConfig
from jepa_router.data import (
    DatasetPreprocessor,
    DatasetSplits,
    RoutingDataset,
    SyntheticWorldGenerator,
    create_splits,
)
from jepa_router.decision import DecisionEngine
from jepa_router.evaluation import (
    DEFAULT_USD_LAMBDAS,
    bootstrap_ci,
    compare_multiple_methods,
    evaluate_router_predictions,
    matrix_meta_for_dataset,
)
from jepa_router.registry import ModelRegistry
from jepa_router.training import TrainingOrchestrator
from jepa_router.utils import (
    ExperimentTracker,
    compute_fingerprint,
    get_git_revision,
    seed_everything,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _estimate_preinvocation_cost_latency(
    registry: ModelRegistry,
    train_ds: RoutingDataset,
    eval_ds: RoutingDataset,
    model_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate cost and latency priors strictly without post-invocation test info."""
    train_mat = train_ds.to_query_matrix(model_ids)
    mean_latency = np.nanmean(train_mat["latency_ms"], axis=0)
    mean_cost = np.nanmean(train_mat["cost_usd"], axis=0)

    eval_mat = eval_ds.to_query_matrix(model_ids)
    texts = eval_mat["query_texts"].tolist()
    n_q = len(texts)
    n_m = len(model_ids)
    cost_hat = np.zeros((n_q, n_m), dtype=np.float32)
    latency_hat = np.broadcast_to(mean_latency[None, :], (n_q, n_m)).astype(np.float32).copy()

    for i, text in enumerate(texts):
        prompt_tok = max(8, int(len(str(text).split()) * 1.3))
        for j, mid in enumerate(model_ids):
            if mid in registry:
                spec = registry.get(mid)
                # Combine registry pre-invocation pricing prior with baseline output prior
                cost_hat[i, j] = spec.compute_cost_usd(prompt_tok, 160)
            else:
                cost_hat[i, j] = float(mean_cost[j])
    return cost_hat, latency_hat


def _per_query_regret(
    q_hat: np.ndarray,
    q_true: np.ndarray,
    cost_usd: np.ndarray,
    cost_hat: np.ndarray,
    lambdas: tuple[float, ...] = DEFAULT_USD_LAMBDAS,
) -> np.ndarray:
    """Per-query utility regret averaged over cost-sensitivity weights."""
    idx = np.arange(len(q_true))
    regrets = np.zeros(len(q_true), dtype=np.float64)
    for lam in lambdas:
        ch = (q_hat - lam * cost_hat).argmax(axis=1)
        util = q_true[idx, ch] - lam * cost_usd[idx, ch]
        oracle = (q_true - lam * cost_usd).max(axis=1)
        regrets += oracle - util
    return regrets / max(1, len(lambdas))


def _apply_jepa_variant(base_cfg: ProjectConfig, method: str) -> tuple[ProjectConfig, bool, bool]:
    """Map JEPA method identifier to (ProjectConfig, use_ema, use_calibration)."""
    cfg = ProjectConfig.from_dict(copy.deepcopy(base_cfg.to_dict()))
    use_ema = True
    use_calibration = True

    if method == "jepa":
        pass
    elif method in {"jepa_det", "jepa_no_prob"}:
        cfg.jepa.probabilistic_mode = "deterministic"
    elif method == "jepa_gaussian":
        cfg.jepa.probabilistic_mode = "gaussian"
    elif method == "jepa_ensemble":
        cfg.jepa.probabilistic_mode = "ensemble"
    elif method == "jepa_no_ema":
        use_ema = False
    elif method == "jepa_no_cond":
        cfg.jepa.disable_model_conditioning = True
    elif method == "jepa_no_vicreg":
        cfg.loss.regularizer = "none"
    elif method == "jepa_sigreg":
        cfg.loss.regularizer = "sigreg"
    elif method == "jepa_sigreg_calibrated":
        cfg.loss.regularizer = "sigreg"
        cfg.loss.ranking_loss_weight = 0.0
    elif method == "jepa_no_ranking":
        cfg.loss.ranking_loss_weight = 0.0
    elif method == "jepa_cosine":
        cfg.loss.prediction_loss = "cosine"
    elif method == "jepa_nll":
        cfg.loss.prediction_loss = "nll"
    elif method == "jepa_no_calibration":
        use_calibration = False
    else:
        raise ValueError(f"Unknown JEPA variant {method!r}")
    cfg.validate()
    return cfg, use_ema, use_calibration


JEPA_VARIANTS = {
    "jepa",
    "jepa_det",
    "jepa_no_prob",
    "jepa_gaussian",
    "jepa_ensemble",
    "jepa_no_ema",
    "jepa_no_cond",
    "jepa_no_vicreg",
    "jepa_sigreg",
    "jepa_sigreg_calibrated",
    "jepa_no_ranking",
    "jepa_cosine",
    "jepa_nll",
    "jepa_no_calibration",
}


class ExperimentPipeline:
    """Reproducible 11-stage experimental pipeline."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.exp_cfg = config
        self.config_hash = config.config_hash()
        self.git_revision = get_git_revision()

    def _build_project_config(self, seed: int) -> ProjectConfig:
        base = ProjectConfig()
        raw = base.to_dict()
        for section, updates in self.exp_cfg.jepa_config.items():
            if section in raw and isinstance(raw[section], dict) and isinstance(updates, dict):
                raw[section].update(updates)
            else:
                raw[section] = updates
        cfg = ProjectConfig.from_dict(raw)
        cfg.data.synthetic_world = self.exp_cfg.dataset_world
        cfg.seed = seed
        cfg.evaluation.seeds = [seed]
        cfg.validate()
        return cfg

    def _prepare_data(self, seed: int) -> tuple[SyntheticWorldGenerator, Any, RoutingDataset, RoutingDataset]:
        gen = SyntheticWorldGenerator(self.exp_cfg.dataset_world)
        seen_ids = gen.registry.seen_model_ids
        raw_ds = gen.generate(
            self.exp_cfg.n_queries,
            seed=seed,
            regime=self.exp_cfg.pretrain_regime,
            only_models=seen_ids,
        )
        strategy = "group" if self.exp_cfg.split_strategy == "iid" else self.exp_cfg.split_strategy
        splits = create_splits(raw_ds, strategy=strategy, seed=seed)
        prep = DatasetPreprocessor().fit(splits.pretrain)
        splits_p = DatasetSplits(
            pretrain=prep.transform(splits.pretrain),
            train_sup=prep.transform(splits.train_sup),
            val=prep.transform(splits.val),
            cal=prep.transform(splits.cal),
            test=prep.transform(splits.test),
            manifest=splits.manifest,
        )

        # Supervised label-budget subsampling strictly inside splits_p.train_sup
        sup_ds = splits_p.train_sup
        if self.exp_cfg.label_budget is not None:
            qids = sup_ds.unique_query_ids()
            n_keep = min(int(self.exp_cfg.label_budget), len(qids))
            rng = np.random.default_rng(seed + 17)
            chosen_idx = rng.choice(len(qids), size=n_keep, replace=False)
            chosen_qids = {qids[i] for i in chosen_idx}
            sup_ds = sup_ds.subset(
                [idx for idx, rec in enumerate(sup_ds.records) if rec.query_id in chosen_qids],
                split_name="train_sup",
            )

        if self.exp_cfg.eval_regime == "iid":
            eval_ds = splits_p.test
        else:
            eval_n = self.exp_cfg.eval_n_queries or max(120, self.exp_cfg.n_queries // 2)
            raw_eval = gen.generate(
                eval_n,
                seed=10000 + seed,
                regime=self.exp_cfg.eval_regime,
                only_models=seen_ids,
            )
            eval_ds = prep.transform(raw_eval)
        return gen, splits_p, sup_ds, eval_ds

    def _run_method(
        self,
        method: str,
        seed: int,
        gen: SyntheticWorldGenerator,
        splits_p: Any,
        sup_ds: RoutingDataset,
        eval_ds: RoutingDataset,
        base_cfg: ProjectConfig,
        run_dir: Path,
        tracker: ExperimentTracker,
    ) -> tuple[BenchmarkResult, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        seen_ids = gen.registry.seen_model_ids
        val_mat = splits_p.val.to_query_matrix(seen_ids)
        val_meta = matrix_meta_for_dataset(splits_p.val, val_mat["query_ids"])
        te_mat = eval_ds.to_query_matrix(seen_ids)
        te_meta = matrix_meta_for_dataset(eval_ds, te_mat["query_ids"])
        te_texts = te_mat["query_texts"].tolist()
        val_texts = val_mat["query_texts"].tolist()

        # Pre-invocation cost & latency priors for baselines (never using test ground truth!)
        cost_prior_val, lat_prior_val = _estimate_preinvocation_cost_latency(
            gen.registry, sup_ds, splits_p.val, seen_ids
        )
        cost_prior_te, lat_prior_te = _estimate_preinvocation_cost_latency(
            gen.registry, sup_ds, eval_ds, seen_ids
        )

        # Subset DatasetSplits cleanly for TrainingOrchestrator when label_budget is set
        train_splits = copy.copy(splits_p)
        train_splits.train_sup = sup_ds
        ds_fp = compute_fingerprint(
            [splits_p.pretrain.fingerprint, sup_ds.fingerprint, eval_ds.fingerprint]
        )

        checkpoint_hash = "none"
        checkpoint_bytes = None
        param_count = None
        cost_hat_val, lat_hat_val = cost_prior_val, lat_prior_val
        cost_hat_te, lat_hat_te = cost_prior_te, lat_prior_te
        unc_te = np.zeros_like(te_mat["quality"], dtype=np.float32)

        t0 = time.perf_counter()
        if method == "oracle":
            q_hat_val = val_mat["quality"]
            q_hat_te = te_mat["quality"]
            cost_hat_val, lat_hat_val = val_mat["cost_usd"], val_mat["latency_ms"]
            cost_hat_te, lat_hat_te = te_mat["cost_usd"], te_mat["latency_ms"]
            train_time_sec = 0.0
            t_inf0 = time.perf_counter()
            inf_latency_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(te_texts))
        elif method in JEPA_VARIANTS:
            jcfg, use_ema, use_cal = _apply_jepa_variant(base_cfg, method)
            ckpt_dir = run_dir / "checkpoints" / method if self.exp_cfg.save_checkpoints else None
            orchestrator = TrainingOrchestrator(jcfg, tracker=tracker)
            bundle = orchestrator.run(
                train_splits,
                seen_ids,
                pretrain_epochs=self.exp_cfg.pretrain_epochs,
                stage2_steps=self.exp_cfg.stage2_steps,
                batch_size=self.exp_cfg.batch_size,
                use_ema=use_ema,
                checkpoint_dir=ckpt_dir,
            )
            train_time_sec = time.perf_counter() - t0
            param_count = int(sum(p.numel() for p in bundle.router.parameters()))
            if bundle.checkpoint_path is not None and bundle.checkpoint_path.exists():
                checkpoint_hash = _sha256_file(bundle.checkpoint_path)
                checkpoint_bytes = int(bundle.checkpoint_path.stat().st_size)

            val_batch = bundle.router.predict_all_models(val_mat["query_emb"], query_meta=val_meta)
            t_inf0 = time.perf_counter()
            te_batch = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)
            inf_latency_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(te_texts))

            q_hat_val = val_batch.quality_mean
            q_hat_te = te_batch.quality_mean
            cost_hat_val = val_batch.pred_cost_usd
            lat_hat_val = val_batch.pred_latency_ms
            cost_hat_te = te_batch.pred_cost_usd
            lat_hat_te = te_batch.pred_latency_ms
            if use_cal and bundle.calibration is not None:
                unc_val_b = bundle.calibration.decomposer.decompose(
                    val_batch, query_emb=val_mat["query_emb"]
                )
                unc_te_b = bundle.calibration.decomposer.decompose(
                    te_batch, query_emb=te_mat["query_emb"]
                )
                unc_te = unc_te_b.total_std
                _ = unc_val_b
            else:
                unc_te = np.zeros_like(q_hat_te, dtype=np.float32)
        else:
            model_obj = self._fit_baseline(method, seed, train_splits, sup_ds, seen_ids)
            train_time_sec = time.perf_counter() - t0
            if hasattr(model_obj, "parameters"):
                param_count = int(sum(p.numel() for p in model_obj.parameters()))
            q_hat_val = model_obj.predict_quality(
                val_mat["query_emb"], query_texts=val_texts, query_meta=val_meta
            )
            t_inf0 = time.perf_counter()
            q_hat_te = model_obj.predict_quality(
                te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta
            )
            inf_latency_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(te_texts))
            if self.exp_cfg.save_checkpoints:
                ckpt_p = run_dir / "checkpoints" / method / f"seed_{seed}.pkl"
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                ckpt_p.write_bytes(pickle.dumps(model_obj))
                checkpoint_hash = _sha256_file(ckpt_p)
                checkpoint_bytes = int(ckpt_p.stat().st_size)

        budget_pts = (
            float(self.exp_cfg.cost_budget_points_usd[0]),
            float(self.exp_cfg.cost_budget_points_usd[1]),
        )
        val_metrics = evaluate_router_predictions(
            q_hat_val,
            val_mat["quality"],
            val_mat["cost_usd"],
            val_mat["latency_ms"],
            cost_hat=cost_hat_val,
            latency_hat=lat_hat_val,
            budget_points_usd=budget_pts,
        )
        te_metrics = evaluate_router_predictions(
            q_hat_te,
            te_mat["quality"],
            te_mat["cost_usd"],
            te_mat["latency_ms"],
            cost_hat=cost_hat_te,
            latency_hat=lat_hat_te,
            budget_points_usd=budget_pts,
        )

        engine = DecisionEngine(RoutingConfig(cost_weight=45.0, risk_weight=0.0))
        dec = engine.decide(q_hat_te, cost_hat_te, lat_hat_te)
        idx = np.arange(len(te_texts))
        chosen = dec.chosen_model_idx
        realized_q = te_mat["quality"][idx, chosen]
        pq_regret = _per_query_regret(q_hat_te, te_mat["quality"], te_mat["cost_usd"], cost_hat_te)

        mean_cost = max(te_metrics["mean_cost_usd"], 1e-9)
        q_per_dollar = te_metrics["mean_quality"] / mean_cost
        throughput_qps = 1000.0 / max(inf_latency_ms, 1e-6)

        if self.exp_cfg.save_raw_predictions:
            raw_path = run_dir / "raw_predictions" / f"{method}_seed{seed}.npz"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                raw_path,
                q_hat=q_hat_te,
                q_true=te_mat["quality"],
                cost_hat=cost_hat_te,
                cost_usd=te_mat["cost_usd"],
                latency_hat=lat_hat_te,
                latency_ms=te_mat["latency_ms"],
                per_query_regret=pq_regret,
                realized_quality=realized_q,
                chosen_idx=chosen,
                unc_total=unc_te,
            )
            tracker.log_metrics(
                "eval",
                seed,
                {"method": method, "regret": te_metrics["regret"], "quality": te_metrics["mean_quality"]},
            )

        res = BenchmarkResult(
            experiment_name=self.exp_cfg.experiment_name,
            method=method,
            dataset=self.exp_cfg.dataset_world,
            seed=seed,
            quality=float(te_metrics["mean_quality"]),
            regret=float(te_metrics["regret"]),
            cost=float(te_metrics["mean_cost_usd"]),
            latency=float(te_metrics["mean_latency_ms"]),
            selection_accuracy=float(te_metrics["top1_acc"]),
            calibration_error=float(te_metrics["ece"]),
            rmse=float(te_metrics["rmse"]),
            brier=float(te_metrics["brier"]),
            kendall_tau=float(te_metrics["kendall_tau"]),
            spearman_rho=float(te_metrics["spearman_rho"]),
            pairwise_acc=float(te_metrics["pairwise_acc"]),
            q_at_low_budget=float(te_metrics["q_at_low_budget"]),
            q_at_mid_budget=float(te_metrics["q_at_mid_budget"]),
            p95_latency_ms=float(te_metrics["p95_latency_ms"]),
            abstention_rate=float(te_metrics["abstention_rate"]),
            quality_per_dollar=float(q_per_dollar),
            train_time_sec=float(train_time_sec),
            inference_latency_ms=float(inf_latency_ms),
            throughput_qps=float(throughput_qps),
            param_count=param_count,
            checkpoint_bytes=checkpoint_bytes,
            regime=self.exp_cfg.eval_regime,
            split_strategy=self.exp_cfg.split_strategy,
            label_budget=self.exp_cfg.label_budget,
            checkpoint_hash=checkpoint_hash,
            config_hash=self.config_hash,
            dataset_fingerprint=ds_fp,
            git_revision=self.git_revision,
            confirmatory=self.exp_cfg.confirmatory,
        )
        return res, val_metrics, pq_regret, realized_q, chosen

    def _fit_baseline(
        self,
        method: str,
        seed: int,
        splits_p: Any,
        sup_ds: RoutingDataset,
        seen_ids: list[str],
    ) -> Any:
        if method == "random":
            return RandomRouter(seed=seed).fit(sup_ds, seen_ids)
        if method == "cheapest":
            return CheapestRouter().fit(sup_ds, seen_ids)
        if method == "strongest":
            return StrongestRouter().fit(sup_ds, seen_ids)
        if method == "rule_based":
            return RuleBasedRouter().fit(sup_ds, seen_ids)
        if method == "knn":
            return KNNRouter(k=min(15, max(1, len(sup_ds.unique_query_ids())))).fit(sup_ds, seen_ids)
        if method == "logistic":
            return LogisticRegressionRouter().fit(sup_ds, seen_ids)
        if method == "xgboost":
            return XGBoostRouter(seed=seed).fit(sup_ds, seen_ids)
        if method == "frozen_ridge":
            return FrozenEmbeddingRegressionRouter().fit(sup_ds, seen_ids)
        if method == "supervised_mlp":
            return SupervisedMLPRouter(steps=self.exp_cfg.stage2_steps, seed=seed).fit(sup_ds, seen_ids)
        if method == "supervised_transformer":
            return SupervisedTransformerRouter(steps=self.exp_cfg.stage2_steps, seed=seed).fit(sup_ds, seen_ids)
        if method == "supervised_same_arch":
            return SupervisedSameArchRouter(steps=self.exp_cfg.stage2_steps, seed=seed).fit(sup_ds, seen_ids)
        if method == "latent_regression":
            return OrdinaryLatentRegressionRouter(
                pretrain_epochs=self.exp_cfg.pretrain_epochs,
                stage2_steps=self.exp_cfg.stage2_steps,
                seed=seed,
            ).fit_two_stage(splits_p.pretrain, sup_ds, seen_ids)
        raise ValueError(f"Unknown routing method {method!r}")

    def run(self) -> ExperimentReport:
        out_root = Path(self.exp_cfg.output_dir) / self.exp_cfg.experiment_name
        out_root.mkdir(parents=True, exist_ok=True)
        self.exp_cfg.save_json(out_root / "experiment_config.json")

        all_results: list[BenchmarkResult] = []
        val_summary: dict[str, list[dict[str, float]]] = {}
        pooled_regret: dict[str, list[np.ndarray]] = {}
        pooled_quality: dict[str, list[np.ndarray]] = {}
        raw_paths: dict[str, str] = {}

        t_exp0 = time.perf_counter()
        for seed in self.exp_cfg.seeds:
            seed_everything(seed)
            seed_dir = out_root / f"seed_{seed}"
            tracker = ExperimentTracker(seed_dir, self.exp_cfg.experiment_name, self.config_hash)
            base_cfg = self._build_project_config(seed)
            gen, splits_p, sup_ds, eval_ds = self._prepare_data(seed)

            for method in self.exp_cfg.methods:
                res, val_m, pq_reg, pq_qual, _ = self._run_method(
                    method, seed, gen, splits_p, sup_ds, eval_ds, base_cfg, seed_dir, tracker
                )
                all_results.append(res)
                val_summary.setdefault(method, []).append(val_m)
                pooled_regret.setdefault(method, []).append(pq_reg)
                pooled_quality.setdefault(method, []).append(pq_qual)
                if self.exp_cfg.save_raw_predictions:
                    raw_paths[f"{method}_seed{seed}"] = str(
                        seed_dir / "raw_predictions" / f"{method}_seed{seed}.npz"
                    )

        # Aggregate across seeds
        aggregated: dict[str, dict[str, Any]] = {}
        metric_fields = (
            "quality",
            "regret",
            "cost",
            "latency",
            "selection_accuracy",
            "calibration_error",
            "rmse",
            "kendall_tau",
            "q_at_low_budget",
            "q_at_mid_budget",
            "quality_per_dollar",
            "train_time_sec",
            "inference_latency_ms",
            "throughput_qps",
        )
        for method in self.exp_cfg.methods:
            m_rows = [r for r in all_results if r.method == method]
            agg_m: dict[str, Any] = {"n_seeds": len(m_rows)}
            for mf in metric_fields:
                vals = [float(getattr(r, mf)) for r in m_rows if getattr(r, mf) is not None]
                if vals:
                    agg_m[mf] = bootstrap_ci(vals, n_bootstrap=500, seed=0)
            aggregated[method] = agg_m

        # Per-query paired comparisons against reference_method with multiple-comparison correction
        paired: dict[str, Any] = {}
        ref = self.exp_cfg.reference_method
        if ref in pooled_regret and len(self.exp_cfg.methods) > 1:
            reg_arrays = {m: np.concatenate(arrs) for m, arrs in pooled_regret.items()}
            qual_arrays = {m: np.concatenate(arrs) for m, arrs in pooled_quality.items()}
            paired["regret_diff_ref_minus_other"] = compare_multiple_methods(
                reg_arrays, ref, correction=self.exp_cfg.correction_method, seed=0
            )
            paired["quality_diff_ref_minus_other"] = compare_multiple_methods(
                qual_arrays, ref, correction=self.exp_cfg.correction_method, seed=1
            )

        val_agg = {
            m: {
                k: float(np.mean([row[k] for row in rows]))
                for k in rows[0]
            }
            for m, rows in val_summary.items()
            if rows
        }

        report = ExperimentReport(
            experiment_name=self.exp_cfg.experiment_name,
            hypothesis=self.exp_cfg.hypothesis,
            config_hash=self.config_hash,
            git_revision=self.git_revision,
            confirmatory=self.exp_cfg.confirmatory,
            config=self.exp_cfg.to_dict(),
            results=all_results,
            aggregated=aggregated,
            paired_comparisons=paired,
            validation_metrics=val_agg,
            raw_predictions_paths=raw_paths,
            execution_metadata={
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "total_wall_time_sec": float(time.perf_counter() - t_exp0),
                "n_seeds": len(self.exp_cfg.seeds),
                "n_methods": len(self.exp_cfg.methods),
            },
        )
        report.save_json(out_root / "experiment_report.json")
        self._write_markdown_summary(report, out_root / "experiment_summary.md")
        return report

    @staticmethod
    def _write_markdown_summary(report: ExperimentReport, path: Path) -> None:
        lines = [
            f"# Experiment Report: {report.experiment_name}",
            "",
            f"- **Hypothesis:** {report.hypothesis}",
            f"- **Classification:** {'Confirmatory' if report.confirmatory else 'Exploratory'}",
            f"- **Config Hash:** `{report.config_hash[:12]}` | **Git:** `{report.git_revision}`",
            "",
            "| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method, stats in report.aggregated.items():
            q = stats.get("quality", {}).get("mean", float("nan"))
            reg = stats.get("regret", {}).get("mean", float("nan"))
            c = stats.get("cost", {}).get("mean", float("nan"))
            lat = stats.get("latency", {}).get("mean", float("nan"))
            acc = stats.get("selection_accuracy", {}).get("mean", float("nan"))
            ece = stats.get("calibration_error", {}).get("mean", float("nan"))
            lines.append(
                f"| `{method}` | {q:.4f} | {reg:.4f} | {c:.6f} | {lat:.1f} | {acc:.3f} | {ece:.4f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
