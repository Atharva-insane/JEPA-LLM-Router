# Experiment Report: main_multimodal_shifted

- **Hypothesis:** Compare full JEPA Router against all classical, linear, supervised neural, and non-EMA baselines under strictly pre-invocation cost/latency priors across three independent synthetic worlds.

- **Classification:** Confirmatory
- **Config Hash:** `c2c434ca8cf2` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8777 | 0.0000 | 0.000919 | 2199.4 | 1.000 | 0.0000 |
| `jepa` | 0.8496 | 0.0339 | 0.001154 | 2421.2 | 0.562 | 0.0380 |
| `latent_regression` | 0.8768 | 0.0641 | 0.002684 | 3681.2 | 0.542 | 0.0570 |
| `supervised_same_arch` | 0.8643 | 0.0716 | 0.002384 | 3411.5 | 0.535 | 0.0592 |
| `supervised_transformer` | 0.8751 | 0.0544 | 0.002212 | 3271.4 | 0.549 | 0.0398 |
| `supervised_mlp` | 0.8728 | 0.0471 | 0.001909 | 3001.2 | 0.514 | 0.0600 |
| `frozen_ridge` | 0.8834 | 0.0656 | 0.002865 | 3828.9 | 0.562 | 0.0392 |
| `xgboost` | 0.8728 | 0.0841 | 0.002824 | 3814.7 | 0.514 | 0.0411 |
| `logistic` | 0.8686 | 0.0755 | 0.002204 | 3270.7 | 0.500 | 0.1578 |
| `knn` | 0.8600 | 0.0640 | 0.002296 | 3395.5 | 0.479 | 0.0424 |
| `rule_based` | 0.8517 | 0.1607 | 0.004315 | 5034.0 | 0.472 | 0.0758 |
| `strongest` | 0.8352 | 0.1178 | 0.003806 | 4631.6 | 0.472 | 0.0346 |
| `cheapest` | 0.5170 | 0.3265 | 0.000135 | 987.4 | 0.035 | 0.2188 |
| `random` | 0.7188 | 0.1871 | 0.001448 | 2538.9 | 0.243 | 0.3068 |
