# Experiment Report: ablation_balanced_general

- **Hypothesis:** Quantify marginal causal impact of EMA target updates, model conditioning, probabilistic prediction, collapse regularizers (VICReg vs SIGReg vs None), pairwise ranking, and downstream calibration.

- **Classification:** Exploratory
- **Config Hash:** `9e51838baa42` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8448 | 0.0428 | 0.001571 | 2563.0 | 0.590 | 0.0617 |
| `jepa_no_ema` | 0.8296 | 0.0413 | 0.001127 | 2249.6 | 0.590 | 0.0696 |
| `jepa_no_cond` | 0.5522 | 0.2812 | 0.000154 | 947.2 | 0.097 | 0.0488 |
| `jepa_no_prob` | 0.8389 | 0.0392 | 0.001223 | 2307.8 | 0.597 | 0.0456 |
| `jepa_no_vicreg` | 0.8474 | 0.0366 | 0.001418 | 2409.5 | 0.562 | 0.0489 |
| `jepa_sigreg` | 0.8466 | 0.0376 | 0.001398 | 2438.7 | 0.542 | 0.0449 |
| `jepa_no_ranking` | 0.8345 | 0.0351 | 0.001108 | 2277.9 | 0.590 | 0.0507 |
| `jepa_cosine` | 0.8337 | 0.0403 | 0.001258 | 2333.9 | 0.556 | 0.0558 |
| `jepa_no_calibration` | 0.8384 | 0.0456 | 0.001503 | 2466.0 | 0.604 | 0.0623 |
| `latent_regression` | 0.8628 | 0.0397 | 0.001678 | 2555.1 | 0.611 | 0.0660 |
| `supervised_same_arch` | 0.8549 | 0.0640 | 0.002178 | 2737.0 | 0.569 | 0.0513 |
