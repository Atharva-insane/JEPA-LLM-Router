# Experiment Report: main_balanced_general

- **Hypothesis:** Compare full JEPA Router against all classical, linear, supervised neural, and non-EMA baselines under strictly pre-invocation cost/latency priors across three independent synthetic worlds.

- **Classification:** Confirmatory
- **Config Hash:** `e0122bae000b` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 0.8771 | 0.0000 | 0.001193 | 2222.1 | 1.000 | 0.0000 |
| `jepa` | 0.8448 | 0.0428 | 0.001571 | 2563.0 | 0.590 | 0.0617 |
| `latent_regression` | 0.8559 | 0.0421 | 0.001626 | 2532.2 | 0.535 | 0.0700 |
| `supervised_same_arch` | 0.8545 | 0.0682 | 0.002164 | 2776.6 | 0.562 | 0.0563 |
| `supervised_transformer` | 0.8557 | 0.0359 | 0.001480 | 2425.3 | 0.590 | 0.0450 |
| `supervised_mlp` | 0.8493 | 0.0360 | 0.001380 | 2313.6 | 0.625 | 0.0663 |
| `frozen_ridge` | 0.8815 | 0.0328 | 0.002059 | 2750.1 | 0.611 | 0.0412 |
| `xgboost` | 0.8660 | 0.0519 | 0.002271 | 2863.7 | 0.590 | 0.0363 |
| `logistic` | 0.8658 | 0.0369 | 0.001629 | 2496.8 | 0.597 | 0.1444 |
| `knn` | 0.8724 | 0.0449 | 0.002235 | 2863.3 | 0.556 | 0.0435 |
| `rule_based` | 0.8698 | 0.0843 | 0.002985 | 3291.9 | 0.521 | 0.0664 |
| `strongest` | 0.8586 | 0.0885 | 0.003287 | 3447.7 | 0.556 | 0.0280 |
| `cheapest` | 0.5522 | 0.2812 | 0.000154 | 947.2 | 0.097 | 0.2436 |
| `random` | 0.7202 | 0.1537 | 0.001042 | 2056.7 | 0.181 | 0.3034 |
