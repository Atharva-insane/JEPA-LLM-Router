"""Milestone 6 full benchmark: Hypotheses H1-H4 across 3 worlds, 13 routers, shifts, and CIs."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.baselines import (  # noqa: E402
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
from jepa_router.config import RoutingConfig  # noqa: E402
from jepa_router.data import (  # noqa: E402
    DatasetPreprocessor,
    SyntheticWorldGenerator,
    create_splits,
)
from jepa_router.evaluation import (  # noqa: E402
    DEFAULT_PARETO_USD_LAMBDAS,
    bootstrap_ci,
    compute_pareto_curve,
    compute_regret,
    compute_routing_outcomes,
    evaluate_router_predictions,
    matrix_meta_for_dataset,
    paired_comparison,
    train_jepa_router,
)
from jepa_router.models import JEPARouterModel, train_jepa_stage2  # noqa: E402
from jepa_router.routing import RoutingEngine  # noqa: E402
from jepa_router.uncertainty import (  # noqa: E402
    FailureRiskCalibrator,
    SplitConformalCalibrator,
    UncertaintyDecomposer,
)
from jepa_router.utils import seed_everything  # noqa: E402


def _eval_preds(q_hat: np.ndarray, ds, seen_ids: list[str]) -> dict[str, float]:
    mat = ds.to_query_matrix(seen_ids)
    return evaluate_router_predictions(
        q_hat,
        mat["quality"],
        mat["cost_usd"],
        mat["latency_ms"],
        budget_points_usd=(0.0005, 0.0020),
    )


def run_full_benchmark(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, object]:
    worlds = ("balanced_general", "specialist_ecosystem", "multimodal_shifted")
    label_budgets = [25, 75, 150, 300]

    out_dir = REPO_ROOT / "artifacts" / "m6_benchmark"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, object] = {
        "seeds": list(seeds),
        "worlds": {},
        "paired_tests": {},
    }

    pareto_plot_data: dict[str, dict[str, np.ndarray]] = {}
    label_plot_data: dict[str, dict[str, dict[int, list[float]]]] = {}
    shift_plot_data: dict[str, dict[str, dict[str, list[float]]]] = {}
    unc_pareto_data: dict[str, dict[str, np.ndarray]] = {}

    for world_id in worlds:
        print(f"=== Benchmark World: {world_id} ===", flush=True)
        gen = SyntheticWorldGenerator(world_id)
        seen_ids = gen.registry.seen_model_ids

        b1_iid: dict[str, list[dict[str, float]]] = {}
        b2_labels: dict[str, dict[int, list[float]]] = {}
        b3_shifts: dict[str, dict[str, list[float]]] = {}
        b4_unc_regret: dict[str, list[float]] = {"det_jepa": [], "risk_aware_jepa": [], "cascade_jepa": []}
        b4_curves_acc: dict[str, list[np.ndarray]] = {"det_jepa": [], "risk_aware_jepa": []}

        for seed in seeds:
            print(f"  seed {seed}...", flush=True)
            seed_everything(seed)
            ds = gen.generate(1200, seed=100 + seed, include_unseen_models=False, label_rate=1.0)
            splits = create_splits(
                ds,
                strategy="group",
                fractions={"pretrain": 0.40, "train_sup": 0.25, "val": 0.10, "cal": 0.10, "test": 0.15},
                seed=seed,
            )
            prep = DatasetPreprocessor().fit(splits.pretrain)
            pre_ds = prep.transform(splits.pretrain)
            sup_ds = prep.transform(splits.train_sup)
            cal_ds = prep.transform(splits.cal)
            te_ds = prep.transform(splits.test)

            # Shifted evaluation sets
            shift_sets = {
                "task_shift": prep.transform(gen.generate(180, seed=300 + seed, regime="task_shift")),
                "difficulty_shift": prep.transform(gen.generate(180, seed=400 + seed, regime="difficulty_shift")),
                "version_shift": prep.transform(gen.generate(180, seed=500 + seed, regime="version_shift")),
                "ood_shift": prep.transform(gen.generate(180, seed=600 + seed, regime="ood_shift")),
            }

            te_mat = te_ds.to_query_matrix(seen_ids)
            te_meta = matrix_meta_for_dataset(te_ds, te_mat["query_ids"])
            te_texts = te_mat["query_texts"].tolist()
            cal_mat = cal_ds.to_query_matrix(seen_ids)
            cal_meta = matrix_meta_for_dataset(cal_ds, cal_mat["query_ids"])
            pre_mat = pre_ds.to_query_matrix(seen_ids)
            pre_meta = matrix_meta_for_dataset(pre_ds, pre_mat["query_ids"])

            # --- B1: Train all 12 baselines + proposed JEPA router ---
            jepa = train_jepa_router(
                pre_ds,
                sup_ds,
                seen_ids,
                predictor_type="film",
                probabilistic_mode="ensemble",
                regularizer="vicreg",
                model_repr_type="hybrid",
                pretrain_epochs=10,
                stage2_steps=300,
                ensemble_size=3,
                seed=seed,
            )
            jepa_te_batch = jepa.predict_all_models(te_mat["query_emb"], query_meta=te_meta)

            ord_reg = OrdinaryLatentRegressionRouter(
                pretrain_epochs=10, stage2_steps=300, seed=seed
            ).fit_two_stage(pre_ds, sup_ds, seen_ids)

            classical_and_sup = [
                RandomRouter(seed=seed),
                CheapestRouter(),
                StrongestRouter(),
                RuleBasedRouter(),
                KNNRouter(k=15),
                LogisticRegressionRouter(),
                XGBoostRouter(seed=seed),
                FrozenEmbeddingRegressionRouter(),
                SupervisedMLPRouter(steps=250, seed=seed),
                SupervisedTransformerRouter(steps=220, seed=seed),
                SupervisedSameArchRouter(steps=250, seed=seed),
            ]
            model_map: dict[str, object] = {}
            preds_te: dict[str, np.ndarray] = {
                "Oracle": te_mat["quality"],
                "JEPA Router": jepa_te_batch.quality_mean,
                ord_reg.name: ord_reg.predict_quality(te_mat["query_emb"], query_meta=te_meta),
            }
            model_map["JEPA Router"] = jepa
            model_map[ord_reg.name] = ord_reg

            for rtr in classical_and_sup:
                rtr.fit(sup_ds, seen_ids)
                model_map[rtr.name] = rtr
                preds_te[rtr.name] = rtr.predict_quality(
                    te_mat["query_emb"], query_texts=te_texts, query_meta=te_meta
                )

            for r_name, qh in preds_te.items():
                m_dict = _eval_preds(qh, te_ds, seen_ids)
                b1_iid.setdefault(r_name, []).append(m_dict)
                if seed == seeds[0] and r_name in {
                    "Oracle",
                    "JEPA Router",
                    "Supervised (same arch)",
                    "Latent Regression (no EMA)",
                    "Supervised MLP",
                    "Frozen Emb + Ridge",
                    "XGBoost",
                }:
                    pareto_plot_data.setdefault(world_id, {})[r_name] = compute_pareto_curve(
                        qh, te_mat["quality"], te_mat["cost_usd"]
                    )

            # --- B2: Label efficiency curve (H2) ---
            sup_qids = sup_ds.unique_query_ids()
            for n_lab in label_budgets:
                chosen_qids = set(sup_qids[:n_lab])
                sub_sup = sup_ds.subset(
                    [i for i, r in enumerate(sup_ds.records) if r.query_id in chosen_qids],
                    split_name="train_sup",
                )
                if n_lab == len(sup_qids) or n_lab == max(label_budgets):
                    jepa_n = jepa
                else:
                    # Reuse frozen pretrained Stage-1 backbone; only retrain Stage-2 quality heads
                    jepa_n = JEPARouterModel(copy.deepcopy(jepa.backbone), head_hidden_dim=96, num_quality_heads=3)
                    train_jepa_stage2(jepa_n, sub_sup, seen_ids, steps=250, batch_size=128, seed=seed)
                qn = jepa_n.predict_all_models(te_mat["query_emb"], query_meta=te_meta).quality_mean
                b2_labels.setdefault("JEPA Router", {}).setdefault(n_lab, []).append(
                    compute_regret(qn, te_mat["quality"], te_mat["cost_usd"])
                )
                for cls_cls, label_name in (
                    (lambda: SupervisedSameArchRouter(steps=220, seed=seed), "Supervised (same arch)"),
                    (lambda: SupervisedMLPRouter(steps=220, seed=seed), "Supervised MLP"),
                    (lambda: FrozenEmbeddingRegressionRouter(), "Frozen Emb + Ridge"),
                    (lambda: KNNRouter(k=10), "kNN"),
                ):
                    rm = cls_cls().fit(sub_sup, seen_ids)
                    qp = rm.predict_quality(te_mat["query_emb"], query_meta=te_meta)
                    b2_labels.setdefault(label_name, {}).setdefault(n_lab, []).append(
                        compute_regret(qp, te_mat["quality"], te_mat["cost_usd"])
                    )

            # --- B3: Distribution shifts & OOD ---
            shift_routers = ["JEPA Router", "Supervised (same arch)", "Supervised MLP", "Frozen Emb + Ridge", "XGBoost"]
            for sh_name, sh_ds in shift_sets.items():
                sh_mat = sh_ds.to_query_matrix(seen_ids)
                sh_meta = matrix_meta_for_dataset(sh_ds, sh_mat["query_ids"])
                sh_texts = sh_mat["query_texts"].tolist()
                for r_name in shift_routers:
                    obj_r = model_map[r_name]
                    if r_name == "JEPA Router":
                        qh = obj_r.predict_all_models(sh_mat["query_emb"], query_meta=sh_meta).quality_mean  # type: ignore[attr-defined]
                    else:
                        qh = obj_r.predict_quality(sh_mat["query_emb"], query_texts=sh_texts, query_meta=sh_meta)  # type: ignore[attr-defined]
                    reg = compute_regret(qh, sh_mat["quality"], sh_mat["cost_usd"])
                    b3_shifts.setdefault(sh_name, {}).setdefault(r_name, []).append(reg)

            # --- B4: Uncertainty-aware vs deterministic routing (H4) on IID + OOD mix ---
            pre_pred = jepa.predict_all_models(pre_mat["query_emb"], query_meta=pre_meta)
            cal_pred = jepa.predict_all_models(cal_mat["query_emb"], query_meta=cal_meta)
            decomp = UncertaintyDecomposer(ood_method="hybrid").fit_ood(
                pre_pred.sx, query_emb_train=pre_mat["query_emb"], split_name="pretrain"
            )
            cal_unc = decomp.decompose(cal_pred, query_emb=cal_mat["query_emb"])
            conformal = SplitConformalCalibrator(alpha=0.10).fit(
                cal_mat["quality"], cal_pred.quality_mean, cal_unc.total_std, split_name="cal"
            )
            fail_cal = FailureRiskCalibrator(failure_threshold=0.15).fit(
                cal_mat["quality"], cal_pred.quality_mean, cal_unc, split_name="cal"
            )

            # Evaluate on combined IID + difficulty_shift + ood_shift stress pool
            stress_q = np.concatenate(
                [te_mat["query_emb"], shift_sets["difficulty_shift"].to_query_matrix(seen_ids)["query_emb"], shift_sets["ood_shift"].to_query_matrix(seen_ids)["query_emb"]],
                axis=0,
            )
            stress_meta = np.concatenate(
                [
                    te_meta,
                    matrix_meta_for_dataset(shift_sets["difficulty_shift"], shift_sets["difficulty_shift"].to_query_matrix(seen_ids)["query_ids"]),
                    matrix_meta_for_dataset(shift_sets["ood_shift"], shift_sets["ood_shift"].to_query_matrix(seen_ids)["query_ids"]),
                ],
                axis=0,
            )
            stress_y = np.concatenate(
                [
                    te_mat["quality"],
                    shift_sets["difficulty_shift"].to_query_matrix(seen_ids)["quality"],
                    shift_sets["ood_shift"].to_query_matrix(seen_ids)["quality"],
                ],
                axis=0,
            )
            stress_c = np.concatenate(
                [
                    te_mat["cost_usd"],
                    shift_sets["difficulty_shift"].to_query_matrix(seen_ids)["cost_usd"],
                    shift_sets["ood_shift"].to_query_matrix(seen_ids)["cost_usd"],
                ],
                axis=0,
            )
            stress_l = np.concatenate(
                [
                    te_mat["latency_ms"],
                    shift_sets["difficulty_shift"].to_query_matrix(seen_ids)["latency_ms"],
                    shift_sets["ood_shift"].to_query_matrix(seen_ids)["latency_ms"],
                ],
                axis=0,
            )

            st_pred = jepa.predict_all_models(stress_q, query_meta=stress_meta)
            st_unc = fail_cal.annotate(
                st_pred.quality_mean, decomp.decompose(st_pred, query_emb=stress_q), conformal=conformal
            )

            b4_unc_regret["det_jepa"].append(compute_regret(st_pred.quality_mean, stress_y, stress_c))
            b4_unc_regret["risk_aware_jepa"].append(
                compute_regret(
                    st_pred.quality_mean,
                    stress_y,
                    stress_c,
                    risk_penalty=st_unc.total_std,
                    risk_weight=0.5,
                )
            )
            # Cascade evaluation at mid cost weight
            casc_eng = RoutingEngine(
                RoutingConfig(cost_weight=45.0, risk_weight=0.35, enable_cascade=True, cascade_confidence_threshold=0.80)
            )
            c_dec = casc_eng.decide(st_pred.quality_mean, st_pred.pred_cost_usd, st_pred.pred_latency_ms, uncertainty=st_unc)
            c_out = compute_routing_outcomes(c_dec.chosen_model_idx, stress_y, stress_c, stress_l)
            b4_unc_regret["cascade_jepa"].append(c_out["mean_quality"] - 45.0 * c_out["mean_cost_usd"])

            b4_curves_acc["det_jepa"].append(compute_pareto_curve(st_pred.quality_mean, stress_y, stress_c))
            b4_curves_acc["risk_aware_jepa"].append(
                compute_pareto_curve(
                    st_pred.quality_mean, stress_y, stress_c, risk_penalty=st_unc.total_std, risk_weight=0.5
                )
            )

        # Aggregate B1–B4 with bootstrap CIs
        b1_summary = {
            r_name: {
                m_key: bootstrap_ci([row[m_key] for row in rows], n_bootstrap=500, seed=0)
                for m_key in rows[0]
            }
            for r_name, rows in b1_iid.items()
        }
        b2_summary = {
            r_name: {
                str(n_lab): bootstrap_ci(vals, n_bootstrap=500, seed=0)
                for n_lab, vals in d.items()
            }
            for r_name, d in b2_labels.items()
        }
        b3_summary = {
            sh_name: {
                r_name: bootstrap_ci(vals, n_bootstrap=500, seed=0)
                for r_name, vals in d.items()
            }
            for sh_name, d in b3_shifts.items()
        }
        b4_summary = {
            "det_vs_risk_regret_paired": paired_comparison(
                b4_unc_regret["risk_aware_jepa"], b4_unc_regret["det_jepa"], n_bootstrap=500, seed=0
            ),
            "det_jepa_stress_regret": bootstrap_ci(b4_unc_regret["det_jepa"], n_bootstrap=500, seed=0),
            "risk_aware_jepa_stress_regret": bootstrap_ci(b4_unc_regret["risk_aware_jepa"], n_bootstrap=500, seed=0),
            "cascade_utility_at_lam45": bootstrap_ci(b4_unc_regret["cascade_jepa"], n_bootstrap=500, seed=0),
        }

        # Paired hypothesis comparisons on IID regret
        jepa_regs = [r["regret"] for r in b1_iid["JEPA Router"]]
        paired_world = {}
        for comp in ("Supervised (same arch)", "Latent Regression (no EMA)", "Supervised MLP", "Frozen Emb + Ridge", "XGBoost"):
            comp_regs = [r["regret"] for r in b1_iid[comp]]
            paired_world[f"JEPA_minus_{comp}"] = paired_comparison(jepa_regs, comp_regs, n_bootstrap=500, seed=0)

        all_results["worlds"][world_id] = {
            "B1_iid": b1_summary,
            "B2_label_efficiency": b2_summary,
            "B3_distribution_shifts": b3_summary,
            "B4_uncertainty_routing": b4_summary,
        }
        all_results["paired_tests"][world_id] = paired_world

        label_plot_data[world_id] = b2_labels
        shift_plot_data[world_id] = b3_shifts
        unc_pareto_data[world_id] = {
            k: np.mean(v, axis=0) for k, v in b4_curves_acc.items()
        }

    # --- Generate Figures ---
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Pareto curves across 3 worlds
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, wid in zip(axes, worlds):
        for r_name, curve in pareto_plot_data[wid].items():
            c_ord = curve[np.argsort(curve[:, 0])]
            ls = "--" if r_name == "Oracle" else "-"
            ax.plot(c_ord[:, 0] * 1000.0, c_ord[:, 1], ls, lw=2, label=r_name)
        ax.set_title(wid)
        ax.set_xlabel("Mean Cost ($ per 1k queries)")
        ax.set_ylabel("Mean Quality")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_pareto_iid.png", dpi=180)
    plt.close(fig)

    # Fig 2: Label efficiency across 3 worlds
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, wid in zip(axes, worlds):
        for r_name, d in label_plot_data[wid].items():
            xs = sorted(d.keys())
            means = [np.mean(d[x]) for x in xs]
            stds = [np.std(d[x]) for x in xs]
            ax.errorbar(xs, means, yerr=stds, marker="o", lw=2, capsize=3, label=r_name)
        ax.set_xscale("log")
        ax.set_title(f"{wid}: Label Efficiency")
        ax.set_xlabel("Labelled Queries")
        ax.set_ylabel("Regret vs Oracle (lower better)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_label_efficiency.png", dpi=180)
    plt.close(fig)

    # Fig 3: Distribution shifts comparison (world = specialist_ecosystem)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sh_dict = shift_plot_data["specialist_ecosystem"]
    sh_names = list(sh_dict.keys())
    r_names = list(sh_dict[sh_names[0]].keys())
    x = np.arange(len(sh_names))
    w = 0.15
    for idx_r, r_name in enumerate(r_names):
        means = [np.mean(sh_dict[s][r_name]) for s in sh_names]
        ax.bar(x + idx_r * w, means, width=w, label=r_name)
    ax.set_xticks(x + w * (len(r_names) - 1) / 2)
    ax.set_xticklabels(sh_names)
    ax.set_ylabel("Regret under Shift (lower better)")
    ax.set_title("Distribution Shift Robustness (specialist_ecosystem)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_shifts.png", dpi=180)
    plt.close(fig)

    # Fig 4: Risk-aware vs deterministic Pareto under IID+Diff+OOD stress
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, wid in zip(axes, worlds):
        for tag, curve in unc_pareto_data[wid].items():
            c_ord = curve[np.argsort(curve[:, 0])]
            ax.plot(c_ord[:, 0] * 1000.0, c_ord[:, 1], lw=2, label=tag)
        ax.set_title(f"{wid}: Stress Pareto (H4)")
        ax.set_xlabel("Mean Cost ($ per 1k queries)")
        ax.set_ylabel("Mean Quality")
    axes[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_uncertainty_pareto.png", dpi=180)
    plt.close(fig)

    (out_dir / "benchmark_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return all_results


if __name__ == "__main__":
    res = run_full_benchmark()
    # Print compact headline table
    for wid, wdata in res["worlds"].items():
        print(f"\n=== {wid} (IID Regret) ===")
        for name, m in wdata["B1_iid"].items():
            reg = m["regret"]
            print(f"  {name:28s} | regret={reg['mean']:.4f} +/- {reg['std']:.4f} | rmse={m['rmse']['mean']:.4f} | top1={m['top1_acc']['mean']:.3f}")
