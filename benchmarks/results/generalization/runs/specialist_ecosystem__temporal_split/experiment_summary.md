# Experiment Report: specialist_ecosystem__temporal_split

- **Hypothesis:** Compare IID vs temporal, task-category, difficulty, version, OOD-category, and cost-regime shifts.

- **Classification:** Confirmatory
- **Config Hash:** `865001e2d773` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8602 | 0.0232 | 0.001027 | 2541.6 | 0.576 | 0.0456 |
| `frozen_ridge` | 0.8771 | 0.0338 | 0.001812 | 2930.3 | 0.639 | 0.0409 |
| `supervised_transformer` | 0.8695 | 0.0252 | 0.001358 | 2691.4 | 0.556 | 0.0379 |
| `supervised_same_arch` | 0.8721 | 0.0311 | 0.001522 | 2752.7 | 0.569 | 0.0523 |
| `latent_regression` | 0.8664 | 0.0299 | 0.001450 | 2720.5 | 0.549 | 0.0533 |
| `strongest` | 0.8192 | 0.1203 | 0.003399 | 3900.3 | 0.514 | 0.0484 |
| `cheapest` | 0.3784 | 0.4628 | 0.000082 | 737.2 | 0.042 | 0.3185 |
