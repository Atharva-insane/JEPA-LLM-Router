# Failure Analysis & Empirical Limitations

> Grounded strictly in reproduced multi-seed experimental artifacts in [`benchmarks/reports/benchmark_report.md`](../benchmarks/reports/benchmark_report.md). Negative and mixed findings are preserved verbatim alongside positive gains.

## 1. Where JEPA Wins vs. Where It Trails

| Regime / Task Slice | JEPA Outcome | Strongest Non-JEPA Method | Verdict & Evidence |
| --- | --- | --- | --- |
| **Multimodal & Shifted Pricing (`multimodal_shifted`)** | `0.0339 ± 0.0093` regret | `supervised_mlp` (`0.0471`), `supervised_transformer` (`0.0544`), `frozen_ridge` (`0.0656`) | **JEPA wins** (Holm-adjusted $p = 3.45 \times 10^{-3}, d = -0.30$ vs Ridge; $p = 1.24 \times 10^{-5}$ vs non-EMA Latent Regression). |
| **IID Seen Models (`balanced_general`)** | `0.0428 ± 0.0067` regret | `frozen_ridge` (`0.0328 ± 0.0073`), `supervised_transformer` (`0.0359 ± 0.0034`) | **Negative finding:** Direct linear/Transformer quality regression beats Stage-1+2 JEPA when query embeddings linearly encode task/difficulty. |
| **IID Seen Models (`specialist_ecosystem`)** | `0.0426 ± 0.0085` regret | `supervised_transformer` (`0.0311 ± 0.0154`), `frozen_ridge` (`0.0350 ± 0.0114`) | **Negative finding:** Full JEPA (`ranking_weight=0.25`) trails Transformer/Ridge, though `jepa_no_ranking` reaches `0.0273 ± 0.0100` (see §3). |
| **Same-Architecture Matched Control** | `0.0428` / `0.0426` / `0.0339` | `supervised_same_arch` (`0.0682` / `0.0436` / `0.0716`) | **JEPA wins across all 3 worlds** ($p = 7.26 \times 10^{-4}$ balanced; $p = 6.93 \times 10^{-4}$ multimodal). |
| **Difficulty Shift (`specialist_ecosystem`)** | `0.0396 ± 0.0037` regret | `supervised_transformer` (`0.0473`), `frozen_ridge` (`0.0577`) | **JEPA generalizes more smoothly** under unseen difficulty skew than supervised Transformer and Ridge. |
| **Temporal Split (`specialist_ecosystem`)** | `0.0232 ± 0.0003` regret | `supervised_transformer` (`0.0252`), `frozen_ridge` (`0.0338`) | **JEPA edges out baselines** across chronological train/test boundaries. |
| **OOD Category Shift (`ood_shift`)** | `0.1137` (bal.) / `0.1713` (spec.) | `strongest` static (`0.0910` / `0.1174`), `frozen_ridge` (`0.1199` / `0.1678`) | **Partial failure for all learned routers:** Heuristic `strongest` beats all learned routers under severe unseen-topic shift when using hash embeddings. |
| **Few-Shot Unseen LLM Onboarding ($k \le 15$)** | `fewshot_lora` `0.0417`, `fewshot_film` `0.0453` regret ($k=15$) | `fewshot_supervised` (`0.0555` regret, `0.2473` RMSE) | **JEPA adapters win consistently** at $k \in \{5, 15\}$; unsupervised `unsup_film` reduces unseen RMSE (`0.2758 → 0.2325`) with zero labels. |

---

## 2. Failure Mode Breakdown

### 2.1 Indirect Supervision Bottleneck on Well-Covered Seen Models
Stage-1 JEPA learns to map pre-invocation context $s_x$ to a 128-dimensional EMA target response latent $s_y$. When response quality is **not** injected linearly into response embeddings (preserving real-world style/length independence), part of the predictor's capacity models semantic response style rather than discriminative correctness signals. On dense seen-model splits, `Frozen Emb + Ridge` (exact L2 ridge regression over 68 pre-invocation features, $0.03\text{s}$ training time) fits `quality` directly without latent compression error.

### 2.2 Pairwise Ranking Loss Hurts Utility Calibration
A striking result in the ablation matrix (`benchmarks/reports/benchmark_report.md` §2):
- On `balanced_general`, removing pairwise ranking (`jepa_no_ranking`) drops regret from `0.0428` to **`0.0351`** (`Δ = -0.0077`).
- On `specialist_ecosystem`, `jepa_no_ranking` drops regret from `0.0426` to **`0.0273`** (`Δ = -0.0153`), beating `frozen_ridge` (`0.0350`) and `supervised_transformer` (`0.0311`).
- **Root Cause:** Margin-based pairwise ranking (`ranking_loss_weight = 0.25`) sharpens quality logits toward `0` and `1` to maximize inter-model separation, distorting the **cardinal expectation** $\hat{y}_m(q)$ required when computing cardinal trade-offs $\hat{y}_m(q) - \lambda \hat{c}_m(q)$.

### 2.3 Model Conditioning Is Structurally Indispensable
Zeroing out model conditioning (`jepa_no_cond`) increases regret catastrophically from `0.0428` to `0.2812` on `balanced_general` and from `0.0426` to `0.4086` on `specialist_ecosystem` (Kendall $\tau = 0.000$, Holm $p \le 3.19 \times 10^{-18}$). Because context latents $s_x$ intentionally depend only on query $q$, model identity conditioning $e_m$ carries 100% of cross-model specialization.

### 2.4 OOD Topic Detection Limitation Under `HashingTextEncoder`
In `calibration_summary.json`, split conformal coverage under IID and `task_shift` meets/exceeds the $90\%$ target (`0.910–0.950`), and `jepa_ensemble` improves NLL from deterministic (`0.485` IID, `15.261` OOD) down to `-0.042` IID and `0.183` OOD. However:
1. Coverage drops under `ood_shift` (`0.751–0.795`), violating nominal coverage because exchangeability fails under covariate shift.
2. Latent OOD AUROC on `ood_shift` is `0.452–0.464` (near random). **Cause:** All offline benchmarks fallback to `HashingTextEncoder` (random token n-gram projection), under which novel OOD topic words hash uniformly inside the same 64-D hypersphere as training queries rather than clustering semantically outside training manifolds as dense pretrained embeddings (`BAAI/bge-base-en-v1.5`) do.

### 2.5 Training Latency vs. Inference Latency
Full 3-member `jepa_ensemble` requires **`38.49s`** CPU training vs **`0.03s`** for `frozen_ridge` and **`6.22s`** for `supervised_transformer`. At inference time, however, `jepa_det` runs in **`0.62 ms/query`** (`1,690 QPS`) and `jepa_ensemble` in **`1.88 ms/query`** (`532 QPS`), accounting for **`< 0.09%`** of typical `~2,200 ms` simulated LLM generation latency.

---

## 2.6 Real LLMRouterBench Findings (`arcc` + `arenahard_coding` + `winogrande`, 20 Real LLMs)
- **Confirming the Routing Plateau:** Using offline hashed embeddings on 660 real multi-domain queries across 20 7B–9B models, `JEPA-SIGReg` (`0.6162` AvgAcc) beats `JEPA-VICReg` (`0.6035`), `JEPA-NoEMA` (`0.6061`), `GraphRouter` (`0.6061`), `FrozenEmb-Ridge` (`0.5934`), `EmbedLLM-MF` (`0.5657`), `FrugalGPT` (`0.5606`), and `RouterDC` (`0.5227`), and statistically matches `Avengers` (`0.6263`, Holm $p=1.00$), yet all routers trail `LRB-BestSingle` (`0.6641`, `Gap@O = 0.1591`).
- **Pareto Frontier Weak Spot:** Under Performance–Cost trade-offs, `Avengers-Pro` achieved `ParetoDist = 0.0704` (`CostSave = 100.0%`), far outperforming `JEPA-SIGReg` (`0.5357`), because `CostLatencyHead` miscalibrated narrow 8B API cost differences whereas `Avengers-Pro` normalizes cluster accuracy and cluster cost directly.

## 3. Concrete Next Research Directions

1. **Lower or remove default `ranking_loss_weight` (0.25 -> 0.0–0.05):** Based on our ablation discovery, unpenalized calibrated BCE + SIGReg regularizer improves cardinal routing regret substantially.
2. **SIGReg by Default:** `jepa_sigreg` outperformed `jepa` (VICReg) on both `balanced_general` (`0.0376` vs `0.0428`) and `specialist_ecosystem` (`0.0346` vs `0.0426`).
3. **Evaluate with Dense Semantic Encoders & Real Benchmarks:** Run `HuggingFaceTextEncoder("BAAI/bge-base-en-v1.5")` on RouterBench / Chatbot Arena logs to evaluate topic-shift Mahalanobis OOD detection beyond hashing projections.
4. **Adaptive Conformal / Covariate-Reweighted Bounds:** Apply covariate-weighted conformal prediction under shift to restore 90% coverage during `ood_shift`.
