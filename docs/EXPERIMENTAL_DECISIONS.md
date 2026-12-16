# Experimental Design Decisions

This document records the key engineering and methodological choices made across the evolution of **JEPA-LLM-Router**.

## 1. Separation of Representation Learning (`Pretrainer`) and Decision Heads (`DownstreamTrainer`)
- **Decision:** Train `JEPABackbone` in Stage 1 solely on `(query, response)` latent prediction + collapse regularization, then freeze (or optionally co-adapt) the backbone and train `QualityHead` / `CostLatencyHead` in Stage 2 **strictly on predicted latents $\hat{s}_y$**.
- **Alternative Rejected:** Training `QualityHead` on ground-truth target representations $s_y = E_{\bar{\theta}}(q, r)$ during Stage 2.
- **Justification:** $s_y$ is unavailable at inference time. Training heads on $s_y$ creates severe train/inference distribution mismatch whenever the predictor's conditional distribution $P(\hat{s}_y \mid s_x, e_m)$ has variance or bias. Training on $\hat{s}_y$ aligns training and test inputs identically.

## 2. Pre-Invocation Cost & Latency Priors for Fair Baseline Comparison
- **Decision:** Neither JEPA nor any baseline receives realized test-query `cost_usd`, `latency_ms`, `response_text`, or `response_embedding`. Baselines that score quality only receive `ModelSpec.compute_cost_usd(est_prompt_tokens, 160)` and training-mean latency per model.
- **Alternative Rejected:** Falling back to ground-truth `cost_usd` inside `evaluate_router_predictions` (which leaks realized completion length at routing time).
- **Justification:** Realized completion length is unknown before LLM invocation. Passing pre-invocation priors ensures fair Pareto and utility comparisons across every router.

## 3. Removal of Synthetic Quality Injection (`legacy/data.py` Fix)
- **Decision:** Generate independent task competence, query difficulty, domain affinity, and verbosity/style factors in `SyntheticWorldGenerator` without injecting $Q$ linearly into $R$.
- **Justification:** Legacy `R = ... + 2.0 * (Q - 0.5) * u_q` created an artificial linear shortcut that inflated JEPA's Stage-1 unsupervised usefulness (`audit_summary.json`: $R \to Q$ $R^2$ dropped from `0.523` to `0.290` once removed). Evaluating without shortcut injection tests whether predictive latent representations help under realistic response variability.

## 4. Predictor-Agnostic Decision Engine (`src/jepa_router/decision/`)
- **Decision:** Standardize predictions into `ModelPrediction(model_id, predicted_quality, quality_uncertainty, predicted_cost, predicted_latency, ood_score)` consumed by `DecisionEngine`.
- **Justification:** Decouples model selection policies (`LinearRiskUtility`, `LCBRiskUtility`, `CostEfficiencyUtility`, `CascadeRoutingPolicy`) from JEPA internals so identical budget, latency, availability, and SLA constraints apply to JEPA, Ridge, Transformer, or API routers alike.

## 5. Multi-Modal Probabilistic Predictors & Decomposed Uncertainty
- **Decision:** Support Gaussian, Mixture-of-Gaussians, and Deep Ensemble predictors alongside explicit decomposition of aleatoric variance, ensemble epistemic disagreement, and latent Mahalanobis/Cosine-kNN OOD scores calibrated via held-out split conformal prediction and failure risk logistic regression.
- **Alternative Rejected:** Legacy `fit_energy` equating in-sample JEPA residual prediction error $\|\hat{s}_y - s_y\|^2$ with epistemic uncertainty.
- **Justification:** High latent residual MSE reflects response-style diversity (aleatoric entropy) as much as epistemic sparsity and underestimates error under covariate shift. Explicit decomposition improves failure detection and selective risk ordering (AURC).

## 6. Multiple-Comparison Correction & Paired Per-Query Statistical Tests
- **Decision:** Evaluate significance on paired per-query outcomes across identical test sets using paired Student's *t*-test, Wilcoxon signed-rank test, paired Cohen's *d*, matched-pairs rank-biserial correlation, and Holm-Bonferroni adjustment (`correction_method: holm`).
- **Justification:** Comparing 10+ baselines against JEPA without multiplicity correction inflates false discovery rates; treating individual queries as independent seeds underestimates variance. Multi-seed CIs + per-query paired Holm-corrected tests provide rigorous statistical evidence.
