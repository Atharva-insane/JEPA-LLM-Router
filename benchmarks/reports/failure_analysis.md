# JEPA-LLM-Router Empirical Failure Analysis

> Generated automatically at `2026-12-16T13:20:10.666955+00:00` from measured benchmark outputs.

## Key Failure Modes & Honest Negative Results

- Negative Finding (`balanced_general`): Non-EMA `latent_regression` (0.0421) matched/beat `jepa` (0.0428).
- Negative Finding (`balanced_general`): Linear `frozen_ridge` (0.0328) outperformed `jepa` (0.0428) on IID seen-model routing.
- Negative Finding (`balanced_general`): `supervised_transformer` (0.0359) outperformed `jepa` (0.0428) on IID seen-model routing.
- Negative Finding (`specialist_ecosystem`): Linear `frozen_ridge` (0.0350) outperformed `jepa` (0.0426) on IID seen-model routing.
- Negative Finding (`specialist_ecosystem`): `supervised_transformer` (0.0311) outperformed `jepa` (0.0426) on IID seen-model routing.
- Negative Ablation (`balanced_general`): `jepa_no_ranking` (0.0351) achieved lower regret than full `jepa` (0.0428), indicating default ranking weight hurt calibration.
- Negative Ablation (`specialist_ecosystem`): `jepa_no_ranking` (0.0273) achieved lower regret than full `jepa` (0.0426), indicating default ranking weight hurt calibration.
- Negative Calibration Finding: With offline HashingTextEncoder features, latent OOD AUROC on `ood_shift` is near-chance (0.464); semantic encoder weights (BGE-base) are needed for topic-level OOD separation.
- Computational cost: `jepa_ensemble` takes 38.49s to train vs 0.026s for `frozen_ridge` (inference overhead remains <0.1% of LLM latency).

## Why Linear / Direct Supervised Models Outperform JEPA on Seen-Model IID Routing

1. **Indirect Supervision Bottleneck**: Two-stage JEPA maps `(query, response)` through a learned 128-d self-supervised latent space before Stage-2 quality regression. When `text_dim = 64` or moderate-dim pretrained embeddings are already linearly informative on well-covered seen models, `Frozen Emb + Ridge` and `Supervised Transformer` directly fit quality labels without bottleneck loss.
2. **Pre-Invocation Unpredictability**: Realized quality contains intrinsic stochastic noise and formatting variability that cannot be deterministically predicted from `s_x` alone; forcing the JEPA predictor to match `s_y` devotes representational capacity to response-style directions orthogonal to quality.
3. **Training & Compute Overhead**: Stage-1 self-supervised pretraining plus Stage-2 ensemble optimization adds significant wall-clock time relative to closed-form Ridge regression while delivering only millisecond-level inference difference (`<1%` of typical LLM latency).

## Where Predictive Latent Structure Provides Measurable Value

- On `balanced_general`, `jepa` regret (0.0428) improves over `supervised_same_arch` (0.0682).
- On `specialist_ecosystem`, `jepa` regret (0.0426) improves over `supervised_same_arch` (0.0436).
- On `specialist_ecosystem`, `jepa` (0.0426) improves over non-EMA `latent_regression` (0.0589).
- On `multimodal_shifted`, `jepa` regret (0.0339) improves over `supervised_same_arch` (0.0716).
- On `multimodal_shifted`, `jepa` (0.0339) improves over non-EMA `latent_regression` (0.0641).
- On `multimodal_shifted`, `jepa` (0.0339) beat linear `frozen_ridge` (0.0656).
- On `multimodal_shifted`, `jepa` (0.0339) beat `supervised_transformer` (0.0544).
- Ablation (`balanced_general`): Removing model conditioning (`jepa_no_cond`) catastrophically increased regret from 0.0428 to 0.2812.
- Ablation (`specialist_ecosystem`): Removing model conditioning (`jepa_no_cond`) catastrophically increased regret from 0.0426 to 0.4086.
- Low-shot unseen-model onboarding (k<=15): `fewshot_film` (mean regret 0.0482) and `fewshot_lora` (0.0449) outperform `fewshot_supervised` (0.0581).
- Unsupervised onboarding: `unsup_film` reduces unseen-model quality RMSE vs `zero_shot` (0.2361 vs 0.2758) using zero quality labels.
