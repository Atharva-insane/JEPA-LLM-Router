# JEPA-LLM-Router

A rigorous, modular PyTorch + Hugging Face research framework investigating **model-conditioned Joint Embedding Predictive Architectures (JEPA)** for **uncertainty-calibrated, cost-aware LLM routing**.

> **Core Scientific Objective:** Rather than assuming JEPA outperforms conventional routing, this project treats every claimed benefit as a falsifiable hypothesis (H1–H4) under strict anti-leakage controls, realistic token-level USD economics, and strong classical/neural baselines.

---

## Table of Contents

1. [Research Hypotheses & Key Findings](#research-hypotheses--key-findings)
2. [Architecture & Package Structure](#architecture--package-structure)
3. [Mathematical Formulation](#mathematical-formulation)
4. [Data Engineering & Anti-Leakage Contract](#data-engineering--anti-leakage-contract)
5. [JEPA Models, Losses & Diagnostics](#jepa-models-losses--diagnostics)
6. [Uncertainty Decomposition & Conformal Calibration](#uncertainty-decomposition--conformal-calibration)
7. [Unseen-LLM Onboarding](#unseen-llm-onboarding)
8. [Routing Engine & Baselines](#routing-engine--baselines)
9. [Experimental Results Summary (Milestones 1–6)](#experimental-results-summary-milestones-16)
10. [Installation, Tests & Reproducibility](#installation-tests--reproducibility)
11. [Legacy JAX Prototype & Roadmap](#legacy-jax-prototype--roadmap)

---

## Research Hypotheses & Key Findings

| Hypothesis | Question | Observed Empirical Verdict (M1–M6) |
|---|---|---|
| **H1 (Representation Quality)** | Does Stage-1 predictive learning improve routing representations? | **Conditional / Partial:** `JEPA Router` consistently beats `Supervised (same arch)` and `Latent Regression (no EMA)` across all 3 synthetic worlds, **but does not beat** direct `Supervised Transformer` or `Frozen Emb + Ridge` on IID seen-model routing once quality leakage is removed from response embeddings. |
| **H2 (Label Efficiency)** | Does Stage-1 JEPA reduce required quality labels? | **Refuted vs. Ridge on seen models:** At $n \in \{25, 75\}$ labels, `JEPA Router` beats `kNN` and `Supervised (same arch)` in `balanced_general`, but `Frozen Emb + Ridge` achieves lower regret due to lower estimator variance when $q$ directly encodes task and difficulty. |
| **H3 (Unseen-Model Onboarding)** | Does JEPA facilitate zero-shot, unsupervised, and few-shot onboarding of unseen LLMs? | **Supported:** JEPA adapters (`film`, `embedding`) substantially outperform `fewshot_supervised` and `kNN` at $k \in \{0, 5, 20, 50\}$. Remarkably, **unsupervised `(q, r)` onboarding with 0 quality labels** (`unsup_film_k50`) beats `fewshot_supervised_k50` and `fewshot_knn_k50` in `specialist_ecosystem`, while `lora` and `embedding_proj` excel at $k=120$. |
| **H4 (Uncertainty-Aware Routing)** | Does decomposed, calibrated uncertainty improve the quality–cost trade-off? | **Supported for OOD & selective risk:** Decomposing aleatoric, epistemic, and OOD uncertainty achieves **0.998–0.999 OOD AUROC** and reduces selective risk AURC by **19%–35%** vs. random / legacy JEPA MSE (`0.670–0.741` vs. `0.523–0.537` failure AUROC). Unconstrained regret gains without abstention are modest. |

For full research specifications and design rationale, see [`docs/RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Architecture & Package Structure

```text
JEPA/
├── src/jepa_router/
│   ├── config.py                  # Validated dataclasses & JSON round-trip configs
│   ├── utils/
│   │   ├── reproducibility.py     # Deterministic seeding + SHA-256 config/data fingerprints
│   │   ├── logging.py             # Structured console + JSONL ExperimentTracker
│   │   └── checkpoints.py         # Versioned checkpoints with provenance hash checks
│   ├── data/
│   │   ├── schemas.py             # ModelSpec, ModelRegistry, RoutingRecord, RoutingDataset
│   │   ├── synthetic.py           # 3 independent multi-factor worlds & 5 shift regimes
│   │   ├── ingestion.py           # JSONL / CSV / Parquet / wide RouterBench loaders
│   │   ├── splits.py              # Group-aware, temporal & hybrid splits + leakage assertions
│   │   └── preprocessing.py       # Train-only scalers with split-guard enforcement
│   ├── encoders/
│   │   ├── text.py                # HuggingFaceTextEncoder (BGE-base) & HashingTextEncoder
│   │   ├── context.py             # Pre-invocation ContextEncoder (no response access)
│   │   ├── target.py              # Stop-gradient TargetEncoder + constant/cosine EMA updater
│   │   └── model_repr.py          # Model representations: id, metadata, behavioural, hybrid
│   ├── models/
│   │   ├── predictors.py          # ConcatMLPPredictor, FiLMPredictor, ConditionalTransformerPredictor
│   │   ├── probabilistic.py       # Deterministic, Gaussian (Woodbury low-rank+diag), Mixture (GMM), Ensemble
│   │   ├── heads.py               # QualityHead (heteroscedastic), CostLatencyHead, JEPARouterModel
│   │   ├── jepa.py                # Unified JEPABackbone
│   │   └── trainer.py             # Stage 1 pretraining, cached-feature Stage 2, SupervisedSameArch
│   ├── losses/
│   │   ├── jepa_losses.py         # MSE, Cosine, Gaussian/Mixture NLL, VICReg, SIGReg, BCE/Huber, Ranking
│   │   └── diagnostics.py         # Variance, covariance, effective rank, isotropy, RidgeCV probes
│   ├── uncertainty/
│   │   ├── estimators.py          # Decomposed aleatoric, epistemic, Cluster-Mahalanobis & Cosine kNN OOD
│   │   └── calibration.py         # SplitConformalCalibrator, FailureRiskCalibrator, ECE, Brier, AURC, AUROC
│   ├── onboarding/
│   │   └── adapters.py            # Zero-shot, unsupervised, few-shot (embedding/proj/FiLM/LoRA/supervised)
│   ├── routing/
│   │   └── engine.py              # Cost/quality/latency/risk constraints, cascades & abstention
│   ├── baselines/
│   │   ├── classical.py           # Random, Cheapest, Strongest, Rule-Based, kNN, LogReg, XGBoost/HGBT, Ridge
│   │   └── neural.py              # SupervisedMLP, SupervisedTransformer, LatentRegression (no EMA), SupervisedSameArch
│   ├── evaluation/
│   │   ├── metrics.py             # USD regret, Pareto curves, quality@budget, Kendall tau, Spearman rho, Top-1
│   │   ├── stats.py               # Bootstrap CIs, paired t-tests, Wilcoxon signed-rank tests
│   │   └── benchmarks.py          # Multi-world training & evaluation helpers
│   └── api/                       # [Milestone 7] FastAPI inference service & client
├── experiments/                   # Reproducible milestone & benchmark scripts (m1..m6)
├── tests/                         # 34 unit, integration, leakage & collapse tests
├── artifacts/                     # Saved JSON summaries and publication figures
└── legacy/                        # Original JAX prototype preserved verbatim
```

---

## Mathematical Formulation

### 1. Pre-Invocation vs. Post-Invocation Representation
- **Context Encoder (Pre-Invocation Only):** $s_x = E_\theta(h_q, x_q) \in \mathbb{R}^{d_z}$ where $h_q = \Phi_{\text{text}}(q)$ and $x_q$ are strictly pre-call query features.
- **Target Encoder (EMA, Post-Invocation):** $s_y = \text{LayerNorm}(E_{\bar{\theta}}(h_q, h_r)) \in \mathbb{R}^{d_z}$ with stop-gradient $\text{sg}(s_y)$ and momentum schedule:
  $$\bar{\theta}_{t+1} = \tau_t \bar{\theta}_t + (1 - \tau_t)\theta_t, \qquad \tau_t = \tau_{\text{end}} - \frac{\tau_{\text{end}} - \tau_{\text{start}}}{2}\left(1 + \cos\left(\frac{\pi t}{T-1}\right)\right).$$
- **Model Conditioning Vector:** $e_m = M_\eta(m, \phi_m, \mathcal{B}_m) \in \mathbb{R}^{d_m}$ fusing learned IDs, structured pricing/parameter metadata $\phi_m$, and unlabelled probe response summaries $\mathcal{B}_m$.

### 2. Conditional & Probabilistic Prediction
Given $(s_x, e_m)$, the conditional predictor $P_\psi(s_x, e_m)$ (`concat_mlp`, `film`, or `transformer`) produces either a deterministic latent $\hat{s}_y$ or a distribution:
- **Low-Rank + Diagonal Gaussian ($\Sigma = D + U U^\top$):** Exact log-likelihood in $O(d_z r^2 + r^3)$ via Matrix Determinant Lemma and Woodbury identity.
- **Mixture Density Predictor (GMM):** $p_\psi(s_y \mid s_x, e_m) = \sum_{k=1}^K \pi_k \mathcal{N}(s_y; \mu_k, \text{diag}(\sigma_k^2))$ to model multi-modal valid response styles.
- **Deep Ensemble:** $\{P_{\psi^{(e)}}\}_{e=1}^E$ separating predictive variance $\mathbb{E}_e[\text{Var}]$ from epistemic disagreement $\text{Var}_e[\mu_e]$.

### 3. Anti-Collapse & Stage-2 Consistency
- **VICReg:** Penalizes sub-unit per-dimension standard deviation and off-diagonal covariance.
- **SIGReg (Sketched Isotropic Gaussian Regularization):** Projects latents onto $K$ random unit directions $u_k \in \mathbb{S}^{d_z - 1}$ and minimizes the weighted $L_2$ distance between the empirical 1D characteristic function and $\varphi_{\mathcal{N}(0,1)}(t) = e^{-t^2/2}$.
- **Train/Inference Alignment:** Quality & ranking heads $g_\omega(s_x, \hat{s}_y, e_m)$ are trained **strictly on predicted latents $\hat{s}_y$** (never ground-truth $s_y$) with BCE/MSE/Huber + pairwise logistic ranking loss + heteroscedastic variance NLL.

### 4. Uncertainty Decomposition & Constrained USD Routing
- **Decomposed Uncertainty:**
  $$\sigma_{\text{alea}}^2 = \mathbb{E}_e[\hat{\sigma}_{y,e}^2] + \alpha_{\text{lat}} \overline{\text{Var}}_{p_\psi}(\hat{s}_y), \qquad \sigma_{\text{epi}}^2 = \text{Var}_e[\hat{y}_e] + \alpha_{\text{lat}} \overline{\text{Var}}_e[\mu_e],$$
  paired with cluster-conditional Mahalanobis + Cosine kNN OOD detection $u_{\text{ood}}(q)$ and split conformal lower confidence bounds $\hat{y}^{\text{LCB}}_{1-\alpha}(q, m)$ calibrated exclusively on `cal`.
- **Routing Decision Rule:**
  $$m^*(q) = \arg\max_{m \in \mathcal{F}(q)} \Big[\hat{y}_m(q) - \lambda_{\text{cost}}\,\hat{c}_m(q) - \lambda_{\text{risk}}\,\sigma_{\text{total}, m}(q) - \lambda_{\text{lat}}\,\frac{\hat{\ell}_m(q)}{1000}\Big]$$
  over real USD token costs $c_m(q) = \frac{T_{\text{in}}}{10^6} p_m^{\text{in}} + \frac{T_{\text{out}}}{10^6} p_m^{\text{out}}$, subject to budget, latency, conformal quality LCB, availability, rate limits, cascades, and OOD/epistemic abstention.

---

## Data Engineering & Anti-Leakage Contract

- **Legacy Defect Diagnosed (`experiments/m1_legacy_audit.py`):** In [`legacy/data.py`](legacy/data.py), quality $Q$ was linearly injected into response embeddings via `2.0 * (Q - 0.5) * q_dir`, yielding a Ridge `R -> Q` $R^2 = \mathbf{0.523 \pm 0.010}$ (up to $0.840$ on `small-8B`), vs. $0.290$ when removed.
- **Independent Synthetic Worlds (`src/jepa_router/data/synthetic.py`):** Three independent worlds (`balanced_general`, `specialist_ecosystem`, `multimodal_shifted`) with 6 tasks, distinct capability matrices, realistic USD token pricing (\$0.08–\$18.00 / 1M tokens), 3 valid response modes (`concise`, `step_by_step`, `structured`), unseen held-out models, and **zero direct quality injection** into response embeddings (`R -> Q` Ridge $R^2 = 0.042\text{–}0.215$).
- **Distribution Shifts:** Supports `iid`, `task_shift`, `difficulty_shift`, `ood_shift`, and `version_shift`.
- **Real Datasets (`src/jepa_router/data/ingestion.py`):** Supports long-format JSONL/CSV/Parquet logs and wide RouterBench-style tables with optional/missing quality labels (`quality=None`, `quality_provenance="none"`).
- **Strict Leakage Guards:**
  - `create_splits` (`group`, `temporal`, `hybrid`) + `assert_no_leakage` prevent `split_group` or timestamp overlap across `pretrain / train_sup / val / cal / test`.
  - `DatasetPreprocessor.fit()` refuses any non-training split (`val`, `cal`, `test`) and stamps the fitted SHA-256 `train_fingerprint` onto transformed splits.
  - `UncertaintyDecomposer.fit_ood()` and `SplitConformalCalibrator.fit()` / `FailureRiskCalibrator.fit()` enforce their permitted splits (`pretrain`/`train_sup` vs. `cal`).

---

## JEPA Models, Losses & Diagnostics

- **Text Encoders:** `HuggingFaceTextEncoder` (configured for `BAAI/bge-base-en-v1.5` with CLS/mean pooling and L2 normalization) and `HashingTextEncoder` for offline testing.
- **Stage-1 Collapse Monitors (`losses/diagnostics.py`):** Tracks per-dimension std, off-diagonal covariance RMS, effective rank $e^{H(\sigma)}$, singular-value isotropy, latent norms, and downstream RidgeCV/Logistic probes on task, difficulty, and quality.

---

## Uncertainty Decomposition & Conformal Calibration

- **OOD Detection:** Cluster-conditional Ledoit-Wolf Mahalanobis + Cosine kNN in context latent $s_x$ and semantic input $h_q$ space.
- **Calibration:** Split conformal two-sided intervals & one-sided LCBs plus `FailureRiskCalibrator` estimating $P(|y - \hat{y}| > \tau \mid u_{\text{alea}}, u_{\text{epi}}, u_{\text{ood}}, \hat{y})$ strictly on `cal`.

---

## Unseen-LLM Onboarding

Implemented in [`src/jepa_router/onboarding/adapters.py`](src/jepa_router/onboarding/adapters.py) without mutating or degrading seen-model routing:
- **Modes:** `zero_shot` (metadata only), `unsupervised` ($k$ unlabelled `(q, r)` logs, 0 quality labels), `few_shot` ($k$ labelled examples).
- **Adapters:** `embedding`, `embedding_proj`, `film`, `lora`, and `supervised` (frozen $s_x$ + fresh head baseline), guarded by `assert_no_leakage` between `onboard_train` and `onboard_test`.

---

## Routing Engine & Baselines

- **Routing Policies (`src/jepa_router/routing/engine.py`):** Cost/latency/quality-LCB constrained selection, risk penalty, uncertainty-gated cascaded escalation, and OOD/epistemic abstention.
- **12 Baselines (`src/jepa_router/baselines/`):** `Random`, `Cheapest`, `Strongest`, `Rule-Based`, `kNN`, `Logistic Regression`, `XGBoost` (uses `HistGradientBoostingRegressor` fallback when `xgboost` is not installed), `Frozen Emb + Ridge`, `Supervised MLP`, `Supervised Transformer`, `Ordinary Latent Regression (no EMA)`, and `Supervised (same arch)`.

---

## Experimental Results Summary (Milestones 1–6)

All experiments are reproducible via `experiments/` and persisted in `artifacts/`:

### 1. Stage-1 Representation & Probe Ablations (`experiments/m3_jepa_ablations.py`, 2 seeds)
- **Anti-collapse:** VICReg and VICReg+SIGReg raise context effective rank (`36.9 -> 38.9–39.5`) and `mean_std` (`0.868 -> 0.983–0.997`).
- **EMA matters for semantic quality:** Removing EMA (`no_ema`) lowers latent prediction MSE (`0.137` vs. `0.176`), yet degrades downstream `difficulty_r2` (`0.485` vs. `0.630`) and `quality_r2` (`0.429` vs. `0.485`), demonstrating that lower latent MSE alone does not guarantee better representations.
- **Model representation:** Unlabelled `behavioural` probe representations achieved the highest `probe_quality_r2` (`0.508` in `balanced_general`, `0.597` in `multimodal_shifted`).

### 2. Uncertainty & Calibration (`experiments/m4_uncertainty_calibration.py`, 2 seeds)
- **Failure Prediction AUROC:** Legacy JEPA prediction-error `energy` performs near chance (**0.523** / **0.537**), whereas `calibrated_risk` reaches **0.670** / **0.741**.
- **Selective Risk AURC:** Drops from `0.175` (random) and `0.167` (legacy energy) to **0.138** (`epistemic`) / **0.143** (`calibrated_risk`) in `balanced_general`, and from `0.171` to **0.112** in `multimodal_shifted`.
- **OOD Separation:** `epistemic` ensemble variance alone gets `0.470–0.520` AUROC on covariate OOD shift, whereas `hybrid` OOD reaches **0.998–0.999** AUROC.
- **Conformal Coverage ($\alpha=0.10$):** `0.899 ± 0.004` (`balanced_general`) and `0.854 ± 0.018` (`multimodal_shifted`), with ECE `0.019–0.028`.

### 3. Unseen-LLM Onboarding (`experiments/m5_onboarding_benchmark.py`, 2 seeds)
- **Zero-shot ($k=0$):** Reduces unseen-model RMSE from `0.807` (`ignore_new_model`) to `0.243–0.261` ($\rho = 0.455\text{–}0.533$).
- **Unsupervised (0 labels):** `unsup_film_k5` reaches `0.228` RMSE / `0.549` $\rho$ in `balanced_general`; `unsup_film_k50` (`0.226` RMSE, `0.563` $\rho$, `0.0383` fleet regret) outperforms `fewshot_supervised_k50` (`0.234` / `0.385` / `0.0587`) and `fewshot_knn_k50` in `specialist_ecosystem`.
- **Few-shot ($k=5..120$):** `film` dominates at $k \in \{5, 20, 50\}$ (`0.217` vs. `0.328` supervised RMSE at $k=5$), while `lora` and `embedding_proj` achieve best performance at $k=120$ (`0.163–0.176` RMSE, `0.688–0.738` $\rho$).

### 4. Full 13-Router IID, Shift & Label-Efficiency Benchmark (`experiments/m6_full_benchmark.py`, 3 seeds)
Mean IID USD regret (lower is better):

| Router | `balanced_general` | `specialist_ecosystem` | `multimodal_shifted` |
|---|---:|---:|---:|
| `Supervised Transformer` | **0.0159 ± 0.0019** | **0.0111 ± 0.0021** | **0.0126 ± 0.0017** |
| `Frozen Emb + Ridge` | 0.0195 ± 0.0009 | 0.0119 ± 0.0008 | 0.0147 ± 0.0018 |
| `JEPA Router` | 0.0199 ± 0.0031 | 0.0158 ± 0.0012 | 0.0171 ± 0.0022 |
| `Supervised MLP` | 0.0223 ± 0.0036 | 0.0151 ± 0.0009 | 0.0201 ± 0.0015 |
| `Latent Regression (no EMA)` | 0.0232 ± 0.0013 | 0.0163 ± 0.0025 | 0.0195 ± 0.0040 |
| `XGBoost` (`sklearn_hgbt`) | 0.0237 ± 0.0011 | 0.0181 ± 0.0030 | 0.0219 ± 0.0008 |
| `Supervised (same arch)` | 0.0267 ± 0.0084 | 0.0181 ± 0.0018 | 0.0329 ± 0.0117 |
| `kNN` | 0.0285 ± 0.0031 | 0.0202 ± 0.0011 | 0.0217 ± 0.0044 |
| `Rule-Based` | 0.0540 ± 0.0084 | 0.1089 ± 0.0068 | 0.0906 ± 0.0074 |
| `Strongest` | 0.0839 ± 0.0050 | 0.1107 ± 0.0067 | 0.0906 ± 0.0088 |
| `Random` | 0.1874 ± 0.0089 | 0.2668 ± 0.0100 | 0.1929 ± 0.0092 |
| `Cheapest` | 0.3276 ± 0.0208 | 0.4326 ± 0.0208 | 0.3420 ± 0.0169 |

Generated figures are saved in [`artifacts/m6_benchmark/figures/`](artifacts/m6_benchmark/figures/):
- `fig1_pareto_iid.png` — Cost–quality Pareto frontiers across all 3 worlds
- `fig2_label_efficiency.png` — Label efficiency ($n \in \{25, 75, 150, 300\}$)
- `fig3_shifts.png` — Regret under `task_shift`, `difficulty_shift`, `version_shift`, and `ood_shift`
- `fig4_uncertainty_pareto.png` — Deterministic vs. risk-aware Pareto under combined stress shifts

---

## Installation, Tests & Reproducibility

```bash
# 1. Install package (editable) with test dependencies
pip install -e ".[dev]" --no-build-isolation

# 2. Run the full test suite (34 tests across Milestones 1–6)
python -m pytest -v

# 3. Reproduce milestone experiments
python experiments/m1_legacy_audit.py
python experiments/m2_data_audit.py
python experiments/m3_jepa_ablations.py
python experiments/m4_uncertainty_calibration.py
python experiments/m5_onboarding_benchmark.py
python experiments/m6_full_benchmark.py
```

---

## Legacy JAX Prototype & Roadmap

- **Legacy JAX Implementation:** The original prototype (`data.py`, `models.py`, `train_jepa.py`, `baselines.py`, `evaluate.py`, `run_experiments.py`, `demo.py`, `README.md`) is preserved verbatim in [`legacy/`](legacy/).
- **Completed Milestones:**
  - **Milestone 1:** Research specification, architecture design, legacy audit & preservation, configs, reproducibility, checkpointing
  - **Milestone 2:** Multi-world data pipeline, real ingestion, group/temporal splits, train-only preprocessing
  - **Milestone 3:** PyTorch JEPA encoders, predictors, probabilistic heads, VICReg/SIGReg, probe diagnostics
  - **Milestone 4:** Quality/ranking heads, decomposed uncertainty, split conformal & failure risk calibration
  - **Milestone 5:** Zero-shot, unsupervised, and few-shot unseen-LLM onboarding
  - **Milestone 6:** 13-router benchmark, distribution shifts, bootstrap CIs & paired hypothesis tests
- **Upcoming Milestones:**
  - **Milestone 7:** FastAPI inference service, Python client, production policy & rate-limit enforcement
  - **Milestone 8:** Final research report (`docs/RESULTS.md`) and release verification
