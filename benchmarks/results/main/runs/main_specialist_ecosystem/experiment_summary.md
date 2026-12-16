# Experiment Report: main_specialist_ecosystem

- **Hypothesis:** Compare full JEPA Router against all classical, linear, supervised neural, and non-EMA baselines under strictly pre-invocation cost/latency priors across three independent synthetic worlds.

- **Classification:** Confirmatory
- **Config Hash:** `bf3e7ad19baf` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8687 | 0.0000 | 0.000661 | 2147.1 | 1.000 | 0.0000 |
| `jepa` | 0.8384 | 0.0426 | 0.001050 | 2527.4 | 0.514 | 0.0464 |
| `latent_regression` | 0.8682 | 0.0589 | 0.002095 | 3076.0 | 0.521 | 0.0575 |
| `supervised_same_arch` | 0.8500 | 0.0436 | 0.001255 | 2577.0 | 0.576 | 0.0620 |
| `supervised_transformer` | 0.8641 | 0.0311 | 0.001295 | 2624.5 | 0.639 | 0.0415 |
| `supervised_mlp` | 0.8677 | 0.0446 | 0.001633 | 2818.5 | 0.590 | 0.0536 |
| `frozen_ridge` | 0.8743 | 0.0350 | 0.001729 | 2853.8 | 0.597 | 0.0373 |
| `xgboost` | 0.8655 | 0.0664 | 0.002240 | 3248.0 | 0.535 | 0.0368 |
| `logistic` | 0.8691 | 0.0482 | 0.001779 | 2855.0 | 0.556 | 0.1350 |
| `knn` | 0.8467 | 0.0609 | 0.001758 | 2938.1 | 0.528 | 0.0474 |
| `rule_based` | 0.7643 | 0.1396 | 0.002169 | 3288.7 | 0.451 | 0.0846 |
| `strongest` | 0.7107 | 0.1317 | 0.000689 | 2469.6 | 0.500 | 0.0465 |
| `cheapest` | 0.4378 | 0.4086 | 0.000081 | 729.1 | 0.035 | 0.3000 |
| `random` | 0.6487 | 0.2376 | 0.001135 | 2276.8 | 0.229 | 0.2824 |
