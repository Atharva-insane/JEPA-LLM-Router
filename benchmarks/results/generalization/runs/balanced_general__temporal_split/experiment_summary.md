# Experiment Report: balanced_general__temporal_split

- **Hypothesis:** Compare IID vs temporal, task-category, difficulty, version, OOD-category, and cost-regime shifts.

- **Classification:** Confirmatory
- **Config Hash:** `63ca3976ad3a` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8566 | 0.0300 | 0.001405 | 2362.5 | 0.556 | 0.0408 |
| `frozen_ridge` | 0.8724 | 0.0290 | 0.001744 | 2518.8 | 0.604 | 0.0423 |
| `supervised_transformer` | 0.8692 | 0.0238 | 0.001321 | 2274.3 | 0.549 | 0.0391 |
| `supervised_same_arch` | 0.8365 | 0.0513 | 0.001551 | 2430.5 | 0.569 | 0.0499 |
| `latent_regression` | 0.8484 | 0.0396 | 0.001474 | 2445.0 | 0.604 | 0.0571 |
| `strongest` | 0.8757 | 0.0883 | 0.003598 | 3627.5 | 0.556 | 0.0452 |
| `cheapest` | 0.4948 | 0.3396 | 0.000155 | 950.3 | 0.097 | 0.2608 |
