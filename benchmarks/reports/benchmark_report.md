# JEPA-LLM-Router Automated Benchmark Report

> Generated automatically at `2026-12-16T13:20:10.666955+00:00` strictly from recorded experimental artifacts. Missing suites are explicitly labeled and never fabricated.

## Suite Execution Completeness

- `main`: AVAILABLE (`benchmarks\results\main\main_summary.json`)
- `ablations`: AVAILABLE (`benchmarks\results\ablations\ablation_summary.json`)
- `generalization`: AVAILABLE (`benchmarks\results\generalization\generalization_summary.json`)
- `calibration`: AVAILABLE (`benchmarks\results\calibration\calibration_summary.json`)
- `onboarding`: AVAILABLE (`benchmarks\results\onboarding\onboarding_summary.json`)
- `efficiency`: AVAILABLE (`benchmarks\results\efficiency\efficiency_summary.json`)

## Empirical Summary: Where JEPA Helps vs. Where It Trails

### Observed Strengths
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

### Negative Findings & Trade-offs
- Negative Finding (`balanced_general`): Non-EMA `latent_regression` (0.0421) matched/beat `jepa` (0.0428).
- Negative Finding (`balanced_general`): Linear `frozen_ridge` (0.0328) outperformed `jepa` (0.0428) on IID seen-model routing.
- Negative Finding (`balanced_general`): `supervised_transformer` (0.0359) outperformed `jepa` (0.0428) on IID seen-model routing.
- Negative Finding (`specialist_ecosystem`): Linear `frozen_ridge` (0.0350) outperformed `jepa` (0.0426) on IID seen-model routing.
- Negative Finding (`specialist_ecosystem`): `supervised_transformer` (0.0311) outperformed `jepa` (0.0426) on IID seen-model routing.
- Negative Ablation (`balanced_general`): `jepa_no_ranking` (0.0351) achieved lower regret than full `jepa` (0.0428), indicating default ranking weight hurt calibration.
- Negative Ablation (`specialist_ecosystem`): `jepa_no_ranking` (0.0273) achieved lower regret than full `jepa` (0.0426), indicating default ranking weight hurt calibration.
- Negative Calibration Finding: With offline HashingTextEncoder features, latent OOD AUROC on `ood_shift` is near-chance (0.464); semantic encoder weights (BGE-base) are needed for topic-level OOD separation.
- Computational cost: `jepa_ensemble` takes 38.49s to train vs 0.026s for `frozen_ridge` (inference overhead remains <0.1% of LLM latency).

---

## 1. Main Routing Benchmark
### Main Benchmark — `balanced_general`

| Method | Quality (↑) | Regret (↓) | Cost USD (↓) | Latency ms | Top-1 Acc (↑) | ECE (↓) | Holm p-adj (vs JEPA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8771 ± 0.0306 | 0.0000 ± 0.0000 | 0.001193 ± 0.000127 | 2222.1 ± 84.9 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | p=1.50e-17 (d=+0.68) |
| `jepa` | 0.8448 ± 0.0254 | 0.0428 ± 0.0067 | 0.001571 ± 0.000096 | 2563.0 ± 67.8 | 0.590 ± 0.118 | 0.0617 ± 0.0288 | ref |
| `latent_regression` | 0.8559 ± 0.0227 | 0.0421 ± 0.0041 | 0.001626 ± 0.000323 | 2532.2 ± 224.6 | 0.535 ± 0.079 | 0.0700 ± 0.0010 | p=1.00e+00 (d=+0.01) |
| `supervised_same_arch` | 0.8545 ± 0.0381 | 0.0682 ± 0.0266 | 0.002164 ± 0.000787 | 2776.6 ± 495.8 | 0.562 ± 0.091 | 0.0563 ± 0.0113 | p=7.26e-04 (d=-0.28) |
| `supervised_transformer` | 0.8557 ± 0.0355 | 0.0359 ± 0.0034 | 0.001480 ± 0.000250 | 2425.3 ± 148.7 | 0.590 ± 0.094 | 0.0450 ± 0.0077 | p=1.00e+00 (d=+0.11) |
| `supervised_mlp` | 0.8493 ± 0.0386 | 0.0360 ± 0.0054 | 0.001380 ± 0.000235 | 2313.6 ± 198.5 | 0.625 ± 0.021 | 0.0663 ± 0.0144 | p=1.00e+00 (d=+0.11) |
| `frozen_ridge` | 0.8815 ± 0.0224 | 0.0328 ± 0.0073 | 0.002059 ± 0.000389 | 2750.1 ± 233.2 | 0.611 ± 0.067 | 0.0412 ± 0.0044 | p=1.00e+00 (d=+0.15) |
| `xgboost` | 0.8660 ± 0.0285 | 0.0519 ± 0.0049 | 0.002271 ± 0.000337 | 2863.7 ± 239.2 | 0.590 ± 0.048 | 0.0363 ± 0.0104 | p=6.54e-01 (d=-0.12) |
| `logistic` | 0.8658 ± 0.0254 | 0.0369 ± 0.0068 | 0.001629 ± 0.000150 | 2496.8 ± 205.2 | 0.597 ± 0.043 | 0.1444 ± 0.0144 | p=1.00e+00 (d=+0.07) |
| `knn` | 0.8724 ± 0.0223 | 0.0449 ± 0.0084 | 0.002235 ± 0.000354 | 2863.3 ± 248.5 | 0.556 ± 0.060 | 0.0435 ± 0.0088 | p=7.95e-01 (d=-0.04) |
| `rule_based` | 0.8698 ± 0.0214 | 0.0843 ± 0.0114 | 0.002985 ± 0.000344 | 3291.9 ± 180.9 | 0.521 ± 0.072 | 0.0664 ± 0.0246 | p=2.68e-05 (d=-0.37) |
| `strongest` | 0.8586 ± 0.0300 | 0.0885 ± 0.0137 | 0.003287 ± 0.000444 | 3447.7 ± 216.9 | 0.556 ± 0.060 | 0.0280 ± 0.0246 | p=7.72e-09 (d=-0.51) |
| `cheapest` | 0.5522 ± 0.0176 | 0.2812 ± 0.0138 | 0.000154 ± 0.000008 | 947.2 ± 49.8 | 0.097 ± 0.064 | 0.2436 ± 0.0115 | p=4.15e-18 (d=-0.91) |
| `random` | 0.7202 ± 0.0596 | 0.1537 ± 0.0216 | 0.001042 ± 0.000147 | 2056.7 ± 183.9 | 0.181 ± 0.064 | 0.3034 ± 0.0329 | p=4.68e-12 (d=-0.62) |

### Main Benchmark — `specialist_ecosystem`

| Method | Quality (↑) | Regret (↓) | Cost USD (↓) | Latency ms | Top-1 Acc (↑) | ECE (↓) | Holm p-adj (vs JEPA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8687 ± 0.0199 | 0.0000 ± 0.0000 | 0.000661 ± 0.000102 | 2147.1 ± 174.5 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | p=1.85e-13 (d=+0.55) |
| `jepa` | 0.8384 ± 0.0203 | 0.0426 ± 0.0085 | 0.001050 ± 0.000178 | 2527.4 ± 180.5 | 0.514 ± 0.094 | 0.0464 ± 0.0088 | ref |
| `latent_regression` | 0.8682 ± 0.0239 | 0.0589 ± 0.0332 | 0.002095 ± 0.000822 | 3076.0 ± 514.1 | 0.521 ± 0.042 | 0.0575 ± 0.0106 | p=7.91e-02 (d=-0.15) |
| `supervised_same_arch` | 0.8500 ± 0.0026 | 0.0436 ± 0.0208 | 0.001255 ± 0.000834 | 2577.0 ± 593.3 | 0.576 ± 0.052 | 0.0620 ± 0.0155 | p=1.00e+00 (d=-0.01) |
| `supervised_transformer` | 0.8641 ± 0.0351 | 0.0311 ± 0.0154 | 0.001295 ± 0.000105 | 2624.5 ± 59.8 | 0.639 ± 0.079 | 0.0415 ± 0.0061 | p=4.02e-01 (d=+0.15) |
| `supervised_mlp` | 0.8677 ± 0.0246 | 0.0446 ± 0.0172 | 0.001633 ± 0.000388 | 2818.5 ± 357.3 | 0.590 ± 0.024 | 0.0536 ± 0.0057 | p=1.00e+00 (d=-0.02) |
| `frozen_ridge` | 0.8743 ± 0.0184 | 0.0350 ± 0.0114 | 0.001729 ± 0.000285 | 2853.8 ± 250.0 | 0.597 ± 0.032 | 0.0373 ± 0.0056 | p=1.00e+00 (d=+0.08) |
| `xgboost` | 0.8655 ± 0.0143 | 0.0664 ± 0.0137 | 0.002240 ± 0.000463 | 3248.0 ± 335.0 | 0.535 ± 0.032 | 0.0368 ± 0.0032 | p=2.94e-02 (d=-0.24) |
| `logistic` | 0.8691 ± 0.0324 | 0.0482 ± 0.0109 | 0.001779 ± 0.000020 | 2855.0 ± 128.8 | 0.556 ± 0.067 | 0.1350 ± 0.0114 | p=1.00e+00 (d=-0.05) |
| `knn` | 0.8467 ± 0.0228 | 0.0609 ± 0.0192 | 0.001758 ± 0.000359 | 2938.1 ± 310.6 | 0.528 ± 0.043 | 0.0474 ± 0.0197 | p=5.64e-02 (d=-0.19) |
| `rule_based` | 0.7643 ± 0.0252 | 0.1396 ± 0.0081 | 0.002169 ± 0.000325 | 3288.7 ± 245.7 | 0.451 ± 0.052 | 0.0846 ± 0.0120 | p=5.98e-12 (d=-0.64) |
| `strongest` | 0.7107 ± 0.0204 | 0.1317 ± 0.0094 | 0.000689 ± 0.000037 | 2469.6 ± 127.8 | 0.500 ± 0.036 | 0.0465 ± 0.0053 | p=3.35e-09 (d=-0.55) |
| `cheapest` | 0.4378 ± 0.0362 | 0.4086 ± 0.0429 | 0.000081 ± 0.000004 | 729.1 ± 36.7 | 0.035 ± 0.032 | 0.3000 ± 0.0098 | p=7.22e-21 (d=-1.27) |
| `random` | 0.6487 ± 0.0551 | 0.2376 ± 0.0195 | 0.001135 ± 0.000240 | 2276.8 ± 274.1 | 0.229 ± 0.075 | 0.2824 ± 0.0258 | p=1.30e-15 (d=-0.79) |

### Main Benchmark — `multimodal_shifted`

| Method | Quality (↑) | Regret (↓) | Cost USD (↓) | Latency ms | Top-1 Acc (↑) | ECE (↓) | Holm p-adj (vs JEPA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8777 ± 0.0146 | 0.0000 ± 0.0000 | 0.000919 ± 0.000167 | 2199.4 ± 258.4 | 1.000 ± 0.000 | 0.0000 ± 0.0000 | p=1.71e-14 (d=+0.62) |
| `jepa` | 0.8496 ± 0.0241 | 0.0339 ± 0.0093 | 0.001154 ± 0.000249 | 2421.2 ± 343.6 | 0.562 ± 0.062 | 0.0380 ± 0.0120 | ref |
| `latent_regression` | 0.8768 ± 0.0065 | 0.0641 ± 0.0160 | 0.002684 ± 0.000552 | 3681.2 ± 561.9 | 0.542 ± 0.036 | 0.0570 ± 0.0078 | p=1.24e-05 (d=-0.40) |
| `supervised_same_arch` | 0.8643 ± 0.0222 | 0.0716 ± 0.0398 | 0.002384 ± 0.001196 | 3411.5 ± 1064.1 | 0.535 ± 0.079 | 0.0592 ± 0.0037 | p=6.93e-04 (d=-0.36) |
| `supervised_transformer` | 0.8751 ± 0.0284 | 0.0544 ± 0.0163 | 0.002212 ± 0.000381 | 3271.4 ± 430.2 | 0.549 ± 0.103 | 0.0398 ± 0.0038 | p=1.23e-01 (d=-0.22) |
| `supervised_mlp` | 0.8728 ± 0.0191 | 0.0471 ± 0.0146 | 0.001909 ± 0.000289 | 3001.2 ± 251.5 | 0.514 ± 0.052 | 0.0600 ± 0.0089 | p=2.52e-01 (d=-0.15) |
| `frozen_ridge` | 0.8834 ± 0.0108 | 0.0656 ± 0.0153 | 0.002865 ± 0.000488 | 3828.9 ± 427.6 | 0.562 ± 0.036 | 0.0392 ± 0.0149 | p=3.45e-03 (d=-0.30) |
| `xgboost` | 0.8728 ± 0.0213 | 0.0841 ± 0.0179 | 0.002824 ± 0.000754 | 3814.7 ± 686.5 | 0.514 ± 0.087 | 0.0411 ± 0.0108 | p=3.97e-05 (d=-0.42) |
| `logistic` | 0.8686 ± 0.0257 | 0.0755 ± 0.0245 | 0.002204 ± 0.000214 | 3270.7 ± 88.6 | 0.500 ± 0.042 | 0.1578 ± 0.0298 | p=2.54e-03 (d=-0.34) |
| `knn` | 0.8600 ± 0.0262 | 0.0640 ± 0.0119 | 0.002296 ± 0.000712 | 3395.5 ± 636.2 | 0.479 ± 0.036 | 0.0424 ± 0.0014 | p=1.13e-06 (d=-0.43) |
| `rule_based` | 0.8517 ± 0.0539 | 0.1607 ± 0.0193 | 0.004315 ± 0.001753 | 5034.0 ± 1423.3 | 0.472 ± 0.048 | 0.0758 ± 0.0088 | p=7.43e-18 (d=-0.86) |
| `strongest` | 0.8352 ± 0.0823 | 0.1178 ± 0.0135 | 0.003806 ± 0.002633 | 4631.6 ± 2117.6 | 0.472 ± 0.048 | 0.0346 ± 0.0028 | p=4.51e-14 (d=-0.74) |
| `cheapest` | 0.5170 ± 0.0105 | 0.3265 ± 0.0171 | 0.000135 ± 0.000007 | 987.4 ± 50.8 | 0.035 ± 0.043 | 0.2188 ± 0.0105 | p=5.27e-21 (d=-1.20) |
| `random` | 0.7188 ± 0.0549 | 0.1871 ± 0.0333 | 0.001448 ± 0.000106 | 2538.9 ± 137.1 | 0.243 ± 0.084 | 0.3068 ± 0.0272 | p=1.05e-14 (d=-0.77) |


## 2. Representation & Objective Ablations
### Representation Ablations — `balanced_general`

| Variant | Quality (↑) | Regret (↓) | Δ Regret vs Full JEPA | Kendall τ (↑) | Holm p-adj |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8448 ± 0.0254 | 0.0428 ± 0.0067 | +0.0000 | 0.652 ± 0.033 | ref |
| `jepa_no_ema` | 0.8296 ± 0.0254 | 0.0413 ± 0.0102 | -0.0015 | 0.631 ± 0.040 | 1.00e+00 |
| `jepa_no_cond` | 0.5522 ± 0.0176 | 0.2812 ± 0.0138 | +0.2384 | 0.000 ± 0.000 | 3.19e-18 |
| `jepa_no_prob` | 0.8389 ± 0.0086 | 0.0392 ± 0.0074 | -0.0036 | 0.652 ± 0.027 | 1.00e+00 |
| `jepa_no_vicreg` | 0.8474 ± 0.0186 | 0.0366 ± 0.0061 | -0.0062 | 0.647 ± 0.031 | 1.00e+00 |
| `jepa_sigreg` | 0.8466 ± 0.0273 | 0.0376 ± 0.0034 | -0.0052 | 0.633 ± 0.038 | 1.00e+00 |
| `jepa_no_ranking` | 0.8345 ± 0.0309 | 0.0351 ± 0.0044 | -0.0077 | 0.622 ± 0.004 | 1.00e+00 |
| `jepa_cosine` | 0.8337 ± 0.0150 | 0.0403 ± 0.0065 | -0.0025 | 0.624 ± 0.028 | 1.00e+00 |
| `jepa_no_calibration` | 0.8384 ± 0.0171 | 0.0456 ± 0.0095 | +0.0028 | 0.638 ± 0.028 | 1.00e+00 |
| `latent_regression` | 0.8628 ± 0.0234 | 0.0397 ± 0.0074 | -0.0031 | 0.652 ± 0.027 | 1.00e+00 |
| `supervised_same_arch` | 0.8549 ± 0.0253 | 0.0640 ± 0.0224 | +0.0212 | 0.552 ± 0.048 | 1.75e-02 |

### Representation Ablations — `specialist_ecosystem`

| Variant | Quality (↑) | Regret (↓) | Δ Regret vs Full JEPA | Kendall τ (↑) | Holm p-adj |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8384 ± 0.0203 | 0.0426 ± 0.0085 | +0.0000 | 0.654 ± 0.069 | ref |
| `jepa_no_ema` | 0.8506 ± 0.0099 | 0.0450 ± 0.0151 | +0.0024 | 0.669 ± 0.079 | 1.00e+00 |
| `jepa_no_cond` | 0.4378 ± 0.0362 | 0.4086 ± 0.0429 | +0.3659 | 0.000 ± 0.000 | 5.56e-21 |
| `jepa_no_prob` | 0.8467 ± 0.0271 | 0.0411 ± 0.0234 | -0.0015 | 0.668 ± 0.027 | 1.00e+00 |
| `jepa_no_vicreg` | 0.8552 ± 0.0391 | 0.0354 ± 0.0188 | -0.0072 | 0.667 ± 0.048 | 1.00e+00 |
| `jepa_sigreg` | 0.8619 ± 0.0111 | 0.0346 ± 0.0116 | -0.0080 | 0.685 ± 0.051 | 1.00e+00 |
| `jepa_no_ranking` | 0.8537 ± 0.0215 | 0.0273 ± 0.0100 | -0.0153 | 0.682 ± 0.030 | 9.41e-02 |
| `jepa_cosine` | 0.8523 ± 0.0143 | 0.0434 ± 0.0138 | +0.0008 | 0.660 ± 0.043 | 1.00e+00 |
| `jepa_no_calibration` | 0.8564 ± 0.0097 | 0.0369 ± 0.0104 | -0.0058 | 0.680 ± 0.044 | 1.00e+00 |
| `latent_regression` | 0.8603 ± 0.0237 | 0.0540 ± 0.0152 | +0.0114 | 0.675 ± 0.065 | 8.76e-02 |
| `supervised_same_arch` | 0.8481 ± 0.0347 | 0.0543 ± 0.0294 | +0.0117 | 0.643 ± 0.078 | 1.00e+00 |


## 3. Generalization & Distribution-Shift Benchmarks
### Generalization Across IID, Temporal, and Distribution-Shift Regimes

| World / Condition | `jepa` Regret | `frozen_ridge` Regret | `supervised_transformer` Regret | `supervised_same_arch` Regret | `strongest` Regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| `balanced_general__temporal_split` | 0.0300 ± 0.0034 | 0.0290 ± 0.0049 | 0.0238 ± 0.0052 | 0.0513 ± 0.0100 | 0.0883 ± 0.0053 |
| `balanced_general__iid` | 0.0391 ± 0.0132 | 0.0328 ± 0.0073 | 0.0359 ± 0.0034 | 0.0448 ± 0.0095 | 0.0885 ± 0.0137 |
| `balanced_general__task_shift` | 0.0278 ± 0.0055 | 0.0288 ± 0.0051 | 0.0250 ± 0.0043 | 0.0291 ± 0.0056 | 0.0873 ± 0.0266 |
| `balanced_general__difficulty_shift` | 0.0410 ± 0.0026 | 0.0524 ± 0.0208 | 0.0410 ± 0.0102 | 0.0506 ± 0.0104 | 0.1129 ± 0.0065 |
| `balanced_general__version_shift` | 0.0473 ± 0.0113 | 0.0347 ± 0.0012 | 0.0372 ± 0.0037 | 0.0460 ± 0.0023 | 0.0759 ± 0.0019 |
| `balanced_general__ood_shift` | 0.1137 ± 0.0258 | 0.1199 ± 0.0094 | 0.1397 ± 0.0205 | 0.1324 ± 0.0195 | 0.0910 ± 0.0117 |
| `specialist_ecosystem__temporal_split` | 0.0232 ± 0.0003 | 0.0338 ± 0.0100 | 0.0252 ± 0.0047 | 0.0311 ± 0.0120 | 0.1203 ± 0.0040 |
| `specialist_ecosystem__iid` | 0.0297 ± 0.0049 | 0.0350 ± 0.0114 | 0.0311 ± 0.0154 | 0.0423 ± 0.0051 | 0.1317 ± 0.0094 |
| `specialist_ecosystem__task_shift` | 0.0225 ± 0.0009 | 0.0286 ± 0.0052 | 0.0218 ± 0.0052 | 0.0341 ± 0.0160 | 0.0475 ± 0.0059 |
| `specialist_ecosystem__difficulty_shift` | 0.0396 ± 0.0037 | 0.0577 ± 0.0124 | 0.0473 ± 0.0172 | 0.0596 ± 0.0232 | 0.1452 ± 0.0036 |
| `specialist_ecosystem__version_shift` | 0.0337 ± 0.0022 | 0.0303 ± 0.0052 | 0.0290 ± 0.0048 | 0.0428 ± 0.0136 | 0.0799 ± 0.0025 |
| `specialist_ecosystem__ood_shift` | 0.1713 ± 0.0310 | 0.1678 ± 0.0312 | 0.1696 ± 0.0194 | 0.1860 ± 0.0329 | 0.1174 ± 0.0022 |


## 4. Uncertainty Calibration & Risk-Aware Routing
### Uncertainty & Calibration Benchmark (Aggregated Across Worlds & Seeds)

| Variant | Regime | ECE (↓) | Brier (↓) | NLL | Conformal Cov. | Interval Width | AURC (Total Std) | OOD AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa_det` | `iid` | 0.0462 ± 0.0132 | 0.0347 ± 0.0053 | 0.485 ± 0.524 | 0.945 ± 0.023 | 0.576 ± 0.070 | 0.0844 ± 0.0095 | N/A |
| `jepa_det` | `ood_shift` | 0.1193 ± 0.0339 | 0.0904 ± 0.0146 | 15.261 ± 7.429 | 0.795 ± 0.065 | 0.533 ± 0.067 | 0.1586 ± 0.0186 | 0.452 ± 0.077 |
| `jepa_det` | `task_shift` | 0.0397 ± 0.0098 | 0.0308 ± 0.0041 | 0.876 ± 1.199 | 0.938 ± 0.023 | 0.545 ± 0.058 | 0.0794 ± 0.0064 | N/A |
| `jepa_ensemble` | `iid` | 0.0389 ± 0.0102 | 0.0294 ± 0.0056 | -0.042 ± 0.022 | 0.946 ± 0.023 | 0.546 ± 0.059 | 0.0885 ± 0.0100 | N/A |
| `jepa_ensemble` | `ood_shift` | 0.1053 ± 0.0440 | 0.0827 ± 0.0165 | 0.183 ± 0.072 | 0.785 ± 0.066 | 0.531 ± 0.079 | 0.1524 ± 0.0161 | 0.464 ± 0.055 |
| `jepa_ensemble` | `task_shift` | 0.0296 ± 0.0115 | 0.0254 ± 0.0035 | -0.063 ± 0.018 | 0.950 ± 0.036 | 0.535 ± 0.063 | 0.0770 ± 0.0070 | N/A |
| `jepa_gaussian` | `iid` | 0.0550 ± 0.0108 | 0.0347 ± 0.0032 | -0.174 ± 0.023 | 0.910 ± 0.043 | 0.515 ± 0.078 | 0.0880 ± 0.0072 | N/A |
| `jepa_gaussian` | `ood_shift` | 0.1260 ± 0.0445 | 0.0941 ± 0.0226 | 0.256 ± 0.177 | 0.751 ± 0.074 | 0.494 ± 0.082 | 0.1736 ± 0.0407 | 0.461 ± 0.167 |
| `jepa_gaussian` | `task_shift` | 0.0353 ± 0.0098 | 0.0282 ± 0.0027 | -0.221 ± 0.021 | 0.933 ± 0.040 | 0.505 ± 0.080 | 0.0804 ± 0.0056 | N/A |


## 5. Unseen-Model Onboarding
### Unseen-Model Onboarding Benchmark (Held-Out New LLM Families)

| Strategy | Labels (k) | Unseen RMSE (↓) | Kendall τ (↑) | Pairwise Acc (↑) | Overall Regret (↓) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zero_shot` | 0 | 0.2758 ± 0.0282 | 0.534 ± 0.058 | 0.770 ± 0.029 | 0.0487 ± 0.0057 |
| `fewshot_emb` | 5 | 0.2354 ± 0.0212 | 0.526 ± 0.053 | 0.766 ± 0.027 | 0.0529 ± 0.0052 |
| `fewshot_film` | 5 | 0.2301 ± 0.0261 | 0.530 ± 0.065 | 0.767 ± 0.032 | 0.0512 ± 0.0105 |
| `fewshot_lora` | 5 | 0.2327 ± 0.0230 | 0.541 ± 0.063 | 0.773 ± 0.031 | 0.0481 ± 0.0085 |
| `fewshot_supervised` | 5 | 0.3099 ± 0.0261 | 0.495 ± 0.037 | 0.750 ± 0.019 | 0.0607 ± 0.0083 |
| `unsup_emb` | 5 | 0.2480 ± 0.0396 | 0.530 ± 0.063 | 0.768 ± 0.032 | 0.0510 ± 0.0079 |
| `unsup_film` | 5 | 0.2377 ± 0.0283 | 0.533 ± 0.058 | 0.769 ± 0.029 | 0.0530 ± 0.0104 |
| `fewshot_emb` | 15 | 0.2273 ± 0.0286 | 0.545 ± 0.052 | 0.775 ± 0.026 | 0.0465 ± 0.0051 |
| `fewshot_film` | 15 | 0.2098 ± 0.0262 | 0.564 ± 0.039 | 0.785 ± 0.020 | 0.0453 ± 0.0055 |
| `fewshot_lora` | 15 | 0.2222 ± 0.0459 | 0.560 ± 0.036 | 0.783 ± 0.018 | 0.0417 ± 0.0071 |
| `fewshot_supervised` | 15 | 0.2473 ± 0.0294 | 0.518 ± 0.032 | 0.761 ± 0.016 | 0.0555 ± 0.0086 |
| `unsup_emb` | 15 | 0.2309 ± 0.0281 | 0.536 ± 0.056 | 0.771 ± 0.028 | 0.0508 ± 0.0076 |
| `unsup_film` | 15 | 0.2325 ± 0.0298 | 0.542 ± 0.058 | 0.774 ± 0.029 | 0.0544 ± 0.0108 |
| `fewshot_emb` | 30 | 0.2196 ± 0.0248 | 0.553 ± 0.042 | 0.779 ± 0.022 | 0.0460 ± 0.0044 |
| `fewshot_film` | 30 | 0.2028 ± 0.0263 | 0.574 ± 0.036 | 0.790 ± 0.019 | 0.0433 ± 0.0047 |
| `fewshot_lora` | 30 | 0.2237 ± 0.0286 | 0.563 ± 0.035 | 0.785 ± 0.019 | 0.0426 ± 0.0036 |
| `fewshot_supervised` | 30 | 0.1895 ± 0.0214 | 0.553 ± 0.029 | 0.779 ± 0.016 | 0.0420 ± 0.0073 |
| `unsup_emb` | 30 | 0.2352 ± 0.0317 | 0.537 ± 0.054 | 0.771 ± 0.027 | 0.0511 ± 0.0084 |
| `unsup_film` | 30 | 0.2372 ± 0.0341 | 0.537 ± 0.064 | 0.772 ± 0.032 | 0.0560 ± 0.0130 |
| `fewshot_emb` | 60 | 0.2156 ± 0.0178 | 0.557 ± 0.040 | 0.782 ± 0.020 | 0.0465 ± 0.0028 |
| `fewshot_film` | 60 | 0.1893 ± 0.0122 | 0.581 ± 0.036 | 0.794 ± 0.018 | 0.0415 ± 0.0045 |
| `fewshot_lora` | 60 | 0.2029 ± 0.0140 | 0.558 ± 0.027 | 0.782 ± 0.015 | 0.0420 ± 0.0072 |
| `fewshot_supervised` | 60 | 0.1800 ± 0.0173 | 0.554 ± 0.039 | 0.780 ± 0.020 | 0.0424 ± 0.0041 |
| `unsup_emb` | 60 | 0.2355 ± 0.0278 | 0.536 ± 0.054 | 0.771 ± 0.027 | 0.0513 ± 0.0091 |
| `unsup_film` | 60 | 0.2371 ± 0.0318 | 0.538 ± 0.062 | 0.772 ± 0.031 | 0.0541 ± 0.0126 |


## 6. Computational Efficiency
### Computational Efficiency Benchmark (CPU Profiling)

| Method | Train Time (s) | Router Latency (ms/q) | Overhead % vs LLM | Throughput (QPS) | Peak Mem (MB) | Params | Ckpt (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa_det` | 29.01 | 0.619 | 0.028% | 1690.0 | 33.8 | 907,560 | 3950.3 |
| `jepa_gaussian` | 22.52 | 0.600 | 0.027% | 1669.1 | 3.8 | 1,006,632 | 4339.4 |
| `jepa_ensemble` | 38.49 | 1.882 | 0.086% | 532.0 | 4.1 | 2,951,852 | 11989.3 |
| `supervised_transformer` | 6.22 | 0.074 | 0.003% | 13710.4 | 0.4 | 0 | 625.3 |
| `supervised_mlp` | 2.25 | 0.019 | 0.001% | 52679.2 | 0.2 | 0 | 175.2 |
| `frozen_ridge` | 0.03 | 0.015 | 0.001% | 67819.1 | 0.3 | 0 | 2.0 |
| `xgboost` | 2.41 | 0.633 | 0.029% | 2068.2 | 1.8 | 0 | 274.3 |
| `cheapest` | 0.00 | 0.000 | 0.000% | 4052048.6 | 0.0 | 0 | 0.2 |


---

## Visualizations
![main_benchmark_comparison](figures/main_benchmark_comparison.png)

![pareto_frontier](figures/pareto_frontier.png)

![routing_regret_comparison](figures/routing_regret_comparison.png)

![category_performance_breakdown](figures/category_performance_breakdown.png)

![ablation_heatmap](figures/ablation_heatmap.png)

![calibration_reliability_diagram](figures/calibration_reliability_diagram.png)

![generalization_performance](figures/generalization_performance.png)

![onboarding_sample_efficiency](figures/onboarding_sample_efficiency.png)

![computational_efficiency](figures/computational_efficiency.png)

