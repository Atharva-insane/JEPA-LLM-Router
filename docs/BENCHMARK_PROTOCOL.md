# JEPA-LLM-Router Benchmark Protocol

This document defines the scientific benchmarking protocol implemented across `experiments/pipeline.py` and `benchmarks/run_benchmarks.py`. Every rule below is enforced in code rather than left as convention.

## 1. Anti-Leakage and Pre-Invocation Fairness

1. **Strict Split Partitioning (`create_splits`)**: Every query identifier (`query_id`) and group identifier (`split_group`) is assigned exclusively to one of `pretrain`, `train_sup`, `val`, `cal`, or `test`.
2. **Pretrain-Only Scaling Statistics (`DatasetPreprocessor.fit`)**: Query embedding normalization, response embedding normalization, and pre-invocation text feature scalers are fit **strictly** on `splits.pretrain`. Attempting to call `.fit()` on `val`, `cal`, or `test` raises `ValueError`.
3. **Zero Post-Invocation Target Information in Pre-Invocation Routing**:
   - No router observes `response_embedding`, `response_text`, realized completion tokens, realized `cost_usd`, or realized `latency_ms` of the evaluation query at routing time.
   - **Pre-Invocation Cost & Latency Priors**: Learned baselines that only score quality (`frozen_ridge`, `supervised_transformer`, `xgboost`, etc.) receive pre-invocation cost priors computed strictly from `ModelSpec.compute_cost_usd(est_prompt_tokens, 160)` and training-split mean latency per model. JEPA variants use their own pre-invocation `CostLatencyHead` predictions (`pred_cost_usd`, `pred_latency_ms`). Realized test `cost_usd` and `latency_ms` are used **exclusively** after selection to measure true outcomes and oracle regret.
   - `oracle` is clearly labeled as the theoretical upper bound with access to ground-truth `quality`, `cost_usd`, and `latency_ms`.

## 2. Benchmark Suites (`benchmarks/configs/`)

| Suite | Config | Scope & Purpose |
| --- | --- | --- |
| Main Routing | `main_benchmark.yaml` | Evaluates 14 routers across `balanced_general`, `specialist_ecosystem`, and `multimodal_shifted` (3 seeds, 320 queries). |
| Representation Ablations | `ablation.yaml` | Tests marginal impact of EMA targets, model conditioning, probabilistic heads, VICReg vs. SIGReg, pairwise ranking, cosine/NLL objectives, and calibration. |
| Generalization & Shift | `generalization.yaml` | Evaluates IID (`group`), temporal (`temporal`), `task_shift`, `difficulty_shift`, `version_shift`, and `ood_shift` splits/regimes. |
| Uncertainty Calibration | `calibration.yaml` | Compares deterministic, Gaussian, and ensemble uncertainty across ECE, Brier, Gaussian NLL, conformal coverage/width, AURC, OOD AUROC, and risk-aware LCB routing. |
| Model Onboarding | `onboarding.yaml` | Evaluates zero-shot, unsupervised (`embedding`, `film`), and few-shot (`embedding`, `film`, `lora`, `supervised`) onboarding on held-out unseen LLMs across `k ∈ {0, 5, 15, 30, 60}`. |
| Computational Efficiency | `efficiency.yaml` | Profiles training wall-clock time, router-only inference ms/query, throughput (QPS), CPU peak traced memory, parameter count, and checkpoint size. |

## 3. Statistical Validity Methodology

- **Multi-Seed Aggregation**: All metrics are aggregated across random seeds with sample mean, sample standard deviation, and 95% percentile bootstrap confidence intervals.
- **Per-Query Paired Testing (`src/jepa_router/evaluation/stats.py`)**: Every learned method is paired against the reference method (`jepa`) on **identical test queries**. Individual queries are never treated as independent experimental seeds; paired bootstrap CIs, paired two-sided Student's *t*-test, and Wilcoxon signed-rank tests are computed on the paired per-query score differences.
- **Effect Sizes**: Both paired Cohen's *d* and matched-pairs rank-biserial correlation accompany *p*-values.
- **Multiple-Comparison Correction**: When comparing multiple baselines or ablation variants simultaneously against a reference, *p*-values are adjusted via **Holm-Bonferroni** (`correction_method: holm`). Benjamini-Hochberg FDR (`bh`) is also supported.
- **Exploratory vs. Confirmatory**: Every experiment specification explicitly tags `confirmatory: true` or `confirmatory: false`.
