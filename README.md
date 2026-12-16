# JEPA-LLM-Router

A modular, experimentally validated PyTorch research framework investigating **model-conditioned Joint Embedding Predictive Architectures (JEPA)** for **cost-aware, uncertainty-calibrated LLM routing**.

> **Scientific Objective:** Rather than assuming JEPA outperforms supervised routing, this project evaluates hypotheses H1–H4 under strict pre-invocation anti-leakage guarantees, token-level USD economics, multi-seed statistical testing with Holm-Bonferroni correction, and transparent reporting of both positive gains and negative findings.

---

## Table of Contents

1. [Overview & Key Contributions](#1-overview--key-contributions)
2. [Architecture Diagram & Repository Structure](#2-architecture-diagram--repository-structure)
3. [Mathematical Formulation](#3-mathematical-formulation)
4. [Methodology & Training Pipeline](#4-methodology--training-pipeline)
5. [Installation & Quick Start](#5-installation--quick-start)
6. [Main Benchmark Results](#6-main-benchmark-results)
7. [Ablation Studies](#7-ablation-studies)
8. [Generalization & Distribution-Shift Benchmarks](#8-generalization--distribution-shift-benchmarks)
9. [Uncertainty Calibration & Risk-Aware Routing](#9-uncertainty-calibration--risk-aware-routing)
10. [Unseen-Model Onboarding](#10-unseen-model-onboarding)
11. [Computational Efficiency](#11-computational-efficiency)
11b. [Official LLMRouterBench Integration (Real Multi-LLM Evaluation)](#official-llmrouterbench-integration-arxiv260107206)
12. [Visualizations](#12-visualizations)
13. [Experimental Setup & Anti-Leakage Guarantees](#13-experimental-setup--anti-leakage-guarantees)
14. [Limitations & Honest Negative Findings](#14-limitations--honest-negative-findings)
15. [Reproducibility Instructions](#15-reproducibility-instructions)
16. [Future Directions](#16-future-directions)

---

## 1. Overview & Key Contributions

**JEPA-LLM-Router** predicts a latent representation $\hat{s}_y = P_\psi(s_x, e_m)$ of the response an unseen or candidate LLM $m$ would produce for query $q$, strictly using **pre-invocation observables** $(q, x_q, \phi_m)$. Predicted latents feed downstream quality, cost, and latency heads, explicit uncertainty decomposition (aleatoric + epistemic + OOD), split conformal calibration, and a predictor-agnostic `DecisionEngine`.

### Core Research Hypotheses & Empirical Verdicts

| Hypothesis | Question | Observed Empirical Verdict (3 Seeds × Multiple Worlds) |
| --- | --- | --- |
| **H1 (Representation Quality)** | Does Stage-1 predictive representation learning improve routing? | **Conditional:** Outperforms matched-architecture `supervised_same_arch` across **all 3 worlds** and wins overall on `multimodal_shifted` (`0.0339` regret vs `0.0656` Ridge, $p = 3.45 \times 10^{-3}$). However, on IID seen-model routing (`balanced_general`, `specialist_ecosystem`), `frozen_ridge` (`0.0328`, `0.0350`) and `supervised_transformer` (`0.0359`, `0.0311`) beat default `jepa` (`0.0428`, `0.0426`). |
| **H2 (Ablation & Objective Design)** | Which components drive JEPA performance? | **Revealing negative & positive results:** Model conditioning $e_m$ is indispensable (`jepa_no_cond`: `0.2812` / `0.4086` regret). Removing pairwise ranking (`jepa_no_ranking`: `0.0351` / `0.0273`) or using `SIGReg` (`0.0376` / `0.0346`) significantly *improves* cardinal utility regret over default `jepa`. |
| **H3 (Unseen-LLM Onboarding)** | Does JEPA facilitate zero-shot, unsupervised, and low-shot LLM onboarding? | **Supported for low-shot ($k \le 15$):** `fewshot_lora` (`0.0417` regret at $k=15$) and `fewshot_film` (`0.0453` regret, `0.2098` RMSE) outperform `fewshot_supervised` (`0.0555` regret, `0.2473` RMSE). Unsupervised `unsup_film` reduces unseen quality RMSE (`0.2758 → 0.2325`) with zero quality labels. |
| **H4 (Uncertainty & Calibration)** | Does decomposed uncertainty improve calibration and shift reliability? | **Supported for NLL & IID calibration, limited on hashed-text OOD:** `jepa_ensemble` cuts Gaussian NLL from `15.26` (det.) to `0.183` under `ood_shift` and achieves `0.946` split conformal coverage IID (`0.950` task shift), while offline hashed-text OOD AUROC remains near-chance (`0.464`). |

---

## 2. Architecture Diagram & Repository Structure

```mermaid
flowchart TB
    subgraph Training["Offline Representation & Decision Training (src/jepa_router/training/)"]
        D["data/ + registry/ (Pretrain Split Only Scalers)"] --> P["Pretrainer (Stage 1: EMA Target + Predictor + VICReg/SIGReg)"]
        P -->|"JEPABackbone (Predicted Latent s_y_hat)"| DT["DownstreamTrainer (Stage 2: Quality + Cost/Latency + Calibrator)"]
        DT --> CK["Versioned Checkpoint (.pt + Config/Data Hashes)"]
    end

    subgraph Runtime["Online Predictor-Agnostic Routing & Feedback (src/jepa_router/)"]
        RC["RequestContext (Query + SLA Constraints)"] --> RT["inference/router.py (RouterRuntime)"]
        CK --> RT
        RT -->|"ModelPrediction (quality, unc, cost, latency, OOD)"| DE["decision/DecisionEngine (Utility + Constraints + Cascade)"]
        DE -->|"RoutingDecision"| MC["inference/model_client.py (Simulated / Provider API)"]
        MC --> RL["inference/response_logger.py (Experience Store)"]
    end
```

Key directories:
- [`src/jepa_router/`](src/jepa_router/): Core package (`models/`, `encoders/`, `losses/`, `training/`, `decision/`, `registry/`, `inference/`, `uncertainty/`, `onboarding/`, `baselines/`, `evaluation/`, `api/`, `data/`).
- [`experiments/`](experiments/): YAML-driven [`ExperimentPipeline`](experiments/pipeline.py), [`ExperimentConfig`](experiments/experiment.py), [`runner.py`](experiments/runner.py), and legacy milestone scripts `m1_..m6`.
- [`benchmarks/`](benchmarks/): 6 benchmark configs ([`benchmarks/configs/`](benchmarks/configs/)), [`run_benchmarks.py`](benchmarks/run_benchmarks.py), persisted results ([`benchmarks/results/`](benchmarks/results/)), and automated reports ([`benchmarks/reports/`](benchmarks/reports/)).
- [`scripts/`](scripts/): [`smoke_test.py`](scripts/smoke_test.py), [`generate_tables.py`](scripts/generate_tables.py), [`generate_plots.py`](scripts/generate_plots.py), [`generate_benchmark_report.py`](scripts/generate_benchmark_report.py).
- [`docs/`](docs/): [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md), [`BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md), [`EXPERIMENTAL_DECISIONS.md`](docs/EXPERIMENTAL_DECISIONS.md), [`FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md), [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
- [`legacy/`](legacy/): Original JAX prototype preserved verbatim.

---

## 3. Mathematical Formulation

Given pre-invocation context $s_x = E_\theta(h_q, x_q) \in \mathbb{R}^{d_z}$, model conditioning vector $e_m = M_\eta(m, \phi_m, \mathcal{B}_m) \in \mathbb{R}^{d_m}$, and stop-gradient EMA target $s_y = \text{sg}(E_{\bar{\theta}}(h_q, h_r))$ with $\bar{\theta}_{t+1} = \tau_t \bar{\theta}_t + (1 - \tau_t)\theta_t$:

1. **Stage-1 Conditional Latent Prediction Objective:**
   $$\mathcal{L}_{\text{JEPA}} = \mathcal{L}_{\text{pred}}\big(P_\psi(s_x, e_m), s_y\big) + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}}(\hat{S}_y),$$
   supporting deterministic MSE, cosine, Gaussian/mixture/ensemble NLL predictions paired with VICReg or SIGReg isotropic Gaussian characteristic-function regularization.
2. **Stage-2 Downstream Heads (Strict Train/Inference Alignment):**
   Quality heads $g_\omega(s_x, \hat{s}_y, e_m)$ and pre-invocation `CostLatencyHead` train exclusively on **predicted** $\hat{s}_y$ (never unavailable target $s_y$).
3. **Constrained Risk-Aware Selection (`DecisionEngine`):**
   $$\mathcal{F}(q) = \{m \in \mathcal{M}_{\text{avail}} : \hat{c}_m(q) \le B_{\max},\ \hat{\ell}_m(q) \le L_{\max},\ \hat{y}_m^{\text{LCB}}(q) \ge Y_{\min}\},$$
   $$m^*(q) = \arg\max_{m \in \mathcal{F}(q)} \big[\hat{y}_m(q) - \lambda_{\text{cost}}\hat{c}_m(q) - \lambda_{\text{risk}}u_{\text{total}}(q,m) - \lambda_{\text{lat}}\hat{\ell}_m(q)\big].$$

---

## 4. Methodology & Training Pipeline

1. **Data & Leakage Control:** Group-aware and chronological splits partition every query ID into disjoint `pretrain`, `train_sup`, `val`, `cal`, and `test`. `DatasetPreprocessor` fits strictly on `pretrain`.
2. **Stage 1 (`Pretrainer`):** Self-supervised latent prediction + collapse diagnostics (effective rank, isotropy, variance/covariance norms).
3. **Stage 2 (`DownstreamTrainer`):** Trains ensemble quality heads + pre-invocation cost/latency estimator strictly from `s_x`, $\hat{s}_y$, and `e_m`.
4. **Stage 3 (`fit_calibration_and_ood`):** Fits Mahalanobis + Cosine-kNN OOD detectors on training latents, and split conformal intervals + failure logistic calibrator strictly on `cal`.

---

## 5. Installation & Quick Start

```bash
pip install -e ".[dev]"

# Verify 12-step end-to-end research pipeline (~7s)
python scripts/smoke_test.py

# Run full pytest verification suite
python -m pytest -v

# Execute all 6 benchmark suites and regenerate reports/plots
python benchmarks/run_benchmarks.py --suite all
python scripts/generate_benchmark_report.py
```

---

## 6. Main Benchmark Results

Measured across 3 seeds (`[0, 1, 2]`), `320` queries per world, under **strictly pre-invocation cost and latency priors** (exact figures reproduced from [`benchmarks/reports/benchmark_report.md`](benchmarks/reports/benchmark_report.md)):

| World | `jepa` Regret | `frozen_ridge` Regret | `supervised_transformer` Regret | `supervised_same_arch` Regret | `latent_regression` Regret | Best Heuristic (`strongest` / `cheapest`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `balanced_general` | `0.0428 ± 0.0067` | **`0.0328 ± 0.0073`** | `0.0359 ± 0.0034` | `0.0682 ± 0.0266` | `0.0421 ± 0.0041` | `0.0885` / `0.2812` |
| `specialist_ecosystem` | `0.0426 ± 0.0085` | `0.0350 ± 0.0114` | **`0.0311 ± 0.0154`** | `0.0436 ± 0.0208` | `0.0589 ± 0.0332` | `0.1317` / `0.4086` |
| `multimodal_shifted` | **`0.0339 ± 0.0093`** | `0.0656 ± 0.0153` | `0.0544 ± 0.0163` | `0.0716 ± 0.0398` | `0.0641 ± 0.0160` | `0.1178` / `0.3265` |

> Holm-Bonferroni corrected Wilcoxon tests vs `jepa`: on `multimodal_shifted`, `jepa` beats `frozen_ridge` ($p = 3.45 \times 10^{-3}, d = -0.30$), `latent_regression` ($p = 1.24 \times 10^{-5}, d = -0.40$), and `supervised_same_arch` ($p = 6.93 \times 10^{-4}, d = -0.36$). Full 14-baseline tables are in [`benchmarks/reports/benchmark_report.md`](benchmarks/reports/benchmark_report.md).

---

## 7. Ablation Studies

| Ablation Variant | `balanced_general` Regret (Δ) | `specialist_ecosystem` Regret (Δ) | Interpretation |
| --- | ---: | ---: | --- |
| `jepa` (Full baseline config) | `0.0428` (`+0.0000`) | `0.0426` (`+0.0000`) | Reference |
| `jepa_no_cond` (Zeroed $e_m$) | `0.2812` (`+0.2384`) | `0.4086` (`+0.3659`) | **Critical failure** ($p \le 3.19 \times 10^{-18}$); proves $e_m$ carries specialization. |
| `jepa_no_ranking` | `0.0351` (`-0.0077`) | **`0.0273`** (`-0.0153`) | **Improves utility calibration:** Removing ranking margin lowers regret. |
| `jepa_sigreg` | `0.0376` (`-0.0052`) | `0.0346` (`-0.0080`) | SIGReg beats default VICReg on both worlds. |
| `jepa_no_ema` | `0.0413` (`-0.0015`) | `0.0450` (`+0.0024`) | Mixed/marginal effect of EMA in 320-query synthetic runs. |

---

## 8. Generalization & Distribution-Shift Benchmarks

Summary of mean regret (`jepa` vs `frozen_ridge` / `supervised_transformer`):
- **Temporal Split:** `0.0300` vs `0.0290`/`0.0238` (`balanced_general`); **`0.0232`** vs `0.0338`/`0.0252` (`specialist_ecosystem`).
- **Difficulty Shift:** **`0.0410`** vs `0.0524`/`0.0410` (`balanced_general`); **`0.0396`** vs `0.0577`/`0.0473` (`specialist_ecosystem`).
- **OOD Shift:** All learned routers degrade under unseen hash-encoded topics (`0.1137–0.1860`), trailing static `strongest` (`0.0910` / `0.1174`).

---

## 9. Uncertainty Calibration & Risk-Aware Routing

| Variant | Regime | ECE (↓) | Brier (↓) | Gaussian NLL (↓) | Conformal Cov. |
| --- | --- | ---: | ---: | ---: | ---: |
| `jepa_det` | `iid` / `ood_shift` | `0.0462` / `0.1193` | `0.0347` / `0.0904` | `0.485` / `15.261` | `0.945` / `0.795` |
| `jepa_gaussian` | `iid` / `ood_shift` | `0.0550` / `0.1260` | `0.0347` / `0.0941` | `-0.174` / `0.256` | `0.910` / `0.751` |
| `jepa_ensemble` | `iid` / `ood_shift` | **`0.0389`** / **`0.1053`** | **`0.0294`** / **`0.0827`** | **`-0.042`** / **`0.183`** | **`0.946`** / `0.785` |

---

## 10. Unseen-Model Onboarding

Evaluated across `balanced_general` & `specialist_ecosystem` on strictly held-out unseen model families (`k = 5, 15, 30, 60`):
- **Zero-shot (`k=0`):** `0.2758` RMSE, `0.0487` regret.
- **Unsupervised (`k=15`, 0 quality labels):** `unsup_emb` (`0.2309` RMSE) and `unsup_film` (`0.2325` RMSE).
- **Low-shot (`k=5, 15`):** `fewshot_lora` achieves `0.0481` (`k=5`) and `0.0417` (`k=15`) regret, beating `fewshot_supervised` (`0.0607` and `0.0555`). By `k=60`, `fewshot_film` reaches `0.0415` regret and `0.581` Kendall $\tau$.

---

## 11. Computational Efficiency

| Method | Train Time (s) | Router Latency (ms/q) | Overhead % vs LLM | Throughput (QPS) | Checkpoint (KB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `frozen_ridge` | `0.03` | `0.015` | `0.001%` | `67,819.1` | `2.0` |
| `supervised_mlp` | `2.25` | `0.019` | `0.001%` | `52,679.2` | `175.2` |
| `supervised_transformer` | `6.22` | `0.074` | `0.003%` | `13,710.4` | `625.3` |
| `jepa_det` | `29.01` | `0.619` | `0.028%` | `1,690.0` | `3,950.3` |
| `jepa_gaussian` | `22.52` | `0.600` | `0.027%` | `1,669.1` | `4,339.4` |
| `jepa_ensemble` | `38.49` | `1.882` | `0.086%` | `532.0` | `11,989.3` |

---

## Official LLMRouterBench Integration (`arXiv:2601.07206`)

Integrated via [`src/jepa_router/integrations/llmrouterbench/`](src/jepa_router/integrations/llmrouterbench/) and [`scripts/run_llmrouterbench.py`](scripts/run_llmrouterbench.py) against official datasets downloaded from `NPULH/LLMRouterBench` (`arcc`, `arenahard_coding`, `winogrande`, **20 real LLMs**, `660` aligned queries = `13,200` evaluated pairs, 3 seeds):

| Method | AvgAcc (↑) | Gain@R (↑) | Gain@B (↑) | Gap@O (↓) | ParetoDist (↓) | Holm p-adj (vs `JEPA-SIGReg`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Oracle` | `0.8232 ± 0.0306` | `+0.3005` | `+0.1591` | `0.0000` | `0.1661` | `p=3.75e-09 (d=-0.54)` |
| `LRB-BestSingle` | **`0.6641 ± 0.0374`** | `+0.1414` | `0.0000` | `0.1591` | `0.3324` | `p=7.51e-01 (d=-0.13)` |
| `Sup-Transformer` | `0.6288 ± 0.0606` | `+0.1061` | `-0.0354` | `0.1944` | `0.2860` | `p=1.00e+00 (d=-0.03)` |
| `Avengers` | `0.6263 ± 0.0504` | `+0.1035` | `-0.0379` | `0.1970` | `0.1714` | `p=1.00e+00 (d=-0.03)` |
| `Avengers-Pro` | `0.6263 ± 0.0504` | `+0.1035` | `-0.0379` | `0.1970` | **`0.0704`** | `p=1.00e+00 (d=-0.03)` |
| **`JEPA-SIGReg`** | `0.6162 ± 0.0537` | `+0.0934` | `-0.0480` | `0.2071` | `0.5357` | `ref` |
| `JEPA-NoEMA` | `0.6061 ± 0.0758` | `+0.0833` | `-0.0581` | `0.2172` | `0.2514` | `p=1.00e+00 (d=+0.03)` |
| `GraphRouter` | `0.6061 ± 0.0525` | `+0.0833` | `-0.0581` | `0.2172` | `0.5307` | `p=1.00e+00 (d=+0.03)` |
| `JEPA-VICReg` | `0.6035 ± 0.0457` | `+0.0808` | `-0.0606` | `0.2197` | `0.3665` | `p=1.00e+00 (d=+0.04)` |
| `FrozenEmb-Ridge` | `0.5934 ± 0.0537` | `+0.0707` | `-0.0707` | `0.2298` | `0.2350` | `p=1.00e+00 (d=+0.06)` |
| `EmbedLLM-MF` | `0.5657 ± 0.0463` | `+0.0429` | `-0.0985` | `0.2576` | `0.1292` | `p=5.72e-01 (d=+0.14)` |
| `FrugalGPT` | `0.5606 ± 0.0660` | `+0.0379` | `-0.1035` | `0.2626` | `0.3060` | `p=5.60e-01 (d=+0.13)` |
| `RouterDC` | `0.5227 ± 0.0273` | `0.0000` | `-0.1414` | `0.3005` | `0.3137` | `p=2.46e-02 (d=+0.21)` |

Key findings from [`benchmarks/reports/llmrouterbench_report.md`](benchmarks/reports/llmrouterbench_report.md):
- **Performance Setting:** Confirms the LLMRouterBench paper's *Routing Plateau*: on the 20-model open pool with offline hash embeddings, `JEPA-SIGReg` (`0.6162` AvgAcc) outperforms `JEPA-VICReg`, `JEPA-NoEMA`, `GraphRouter`, `FrozenEmb-Ridge`, `EmbedLLM-MF`, `FrugalGPT`, and `RouterDC`, and ties statistically with `Avengers` and `Sup-Transformer`, while trailing `LRB-BestSingle` (`0.6641`).
- **Performance–Cost Frontier:** `Avengers-Pro` dominates the Pareto frontier (`ParetoDist = 0.0704`, `CostSave = 100.0%`), whereas `JEPA-SIGReg` (`0.5357`) suffers from `CostLatencyHead` miscalibration across homogeneous-cost 8B models.
- **Ablation Confirmation (`h5_sigreg_calibrated_bce`):** On `specialist_ecosystem`, combining `SIGReg + ranking_loss_weight=0.0` (`0.0279` regret, `$0.000920`) outperformed default `jepa` (`0.0439`), `supervised_transformer` (`0.0311`), and `frozen_ridge` (`0.0350`).

---

## 12. Visualizations

All figures below are generated automatically from persisted experimental outputs by [`scripts/generate_plots.py`](scripts/generate_plots.py):

- ![Main Benchmark Comparison](benchmarks/reports/figures/main_benchmark_comparison.png)
- ![Pareto Frontier](benchmarks/reports/figures/pareto_frontier.png)
- ![Routing Regret Comparison](benchmarks/reports/figures/routing_regret_comparison.png)
- ![Ablation Heatmap](benchmarks/reports/figures/ablation_heatmap.png)
- ![Calibration Reliability Diagram](benchmarks/reports/figures/calibration_reliability_diagram.png)
- ![Generalization Performance](benchmarks/reports/figures/generalization_performance.png)
- ![Onboarding Sample Efficiency](benchmarks/reports/figures/onboarding_sample_efficiency.png)
- ![Computational Efficiency](benchmarks/reports/figures/computational_efficiency.png)
- ![Category Performance Breakdown](benchmarks/reports/figures/category_performance_breakdown.png)
- ![LLMRouterBench Performance](benchmarks/reports/figures/llmrouterbench_performance.png)
- ![LLMRouterBench Pareto](benchmarks/reports/figures/llmrouterbench_pareto.png)

---

## 13. Experimental Setup & Anti-Leakage Guarantees

See [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md) for the full protocol: deterministic `group` and `temporal` splits, `pretrain`-only feature fitting, explicit `Registry` pre-invocation pricing priors (never realized test `cost_usd`), paired per-query bootstrap + Holm-Bonferroni correction, and separated raw `.npz` predictions under [`benchmarks/results/`](benchmarks/results/).

---

## 14. Limitations & Honest Negative Findings

1. All 6 full benchmark suites ran offline using `SyntheticWorldGenerator` and `HashingTextEncoder` (rather than GPU `BAAI/bge-base-en-v1.5` embeddings on live LLM outputs), under which hashed OOD topic detection degrades to `0.464` AUROC.
2. Direct `frozen_ridge` and `supervised_transformer` remain stronger and orders of magnitude faster to train than Stage-1+2 JEPA on well-covered IID seen models.
3. Default ranking regularization (`ranking_loss_weight=0.25`) degraded cardinal utility calibration relative to `jepa_no_ranking`.

Full discussion: [`docs/FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md).

---

## 15. Reproducibility Instructions

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Every reported number is tied to YAML configs in [`benchmarks/configs/`](benchmarks/configs/), raw `.npz` predictions, SHA-256 config/dataset/checkpoint hashes, and [`benchmarks/reports/benchmark_report.md`](benchmarks/reports/benchmark_report.md).

---

## 16. Future Directions

- Evaluate `HuggingFaceTextEncoder("BAAI/bge-base-en-v1.5")` on real multi-LLM logs (RouterBench / Arena) using the provided [`ingestion.py`](src/jepa_router/data/ingestion.py) adapters.
- Adopt SIGReg + calibrated BCE (`ranking_loss_weight = 0.0`) as the default Stage-1/2 configuration.
- Integrate covariate-reweighted conformal prediction to maintain $1-\alpha$ coverage under non-exchangeable OOD shifts.
