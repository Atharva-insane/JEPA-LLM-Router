# Experiment Report: ablation_specialist_ecosystem

- **Hypothesis:** Quantify marginal causal impact of EMA target updates, model conditioning, probabilistic prediction, collapse regularizers (VICReg vs SIGReg vs None), pairwise ranking, and downstream calibration.

- **Classification:** Exploratory
- **Config Hash:** `8d3ad71af5e1` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa` | 0.8384 | 0.0426 | 0.001050 | 2527.4 | 0.514 | 0.0464 |
| `jepa_no_ema` | 0.8506 | 0.0450 | 0.001569 | 2842.7 | 0.569 | 0.0498 |
| `jepa_no_cond` | 0.4378 | 0.4086 | 0.000081 | 729.1 | 0.035 | 0.0670 |
| `jepa_no_prob` | 0.8467 | 0.0411 | 0.001212 | 2590.4 | 0.528 | 0.0433 |
| `jepa_no_vicreg` | 0.8552 | 0.0354 | 0.001245 | 2617.0 | 0.486 | 0.0474 |
| `jepa_sigreg` | 0.8619 | 0.0346 | 0.001393 | 2713.6 | 0.549 | 0.0428 |
| `jepa_no_ranking` | 0.8537 | 0.0273 | 0.000953 | 2458.5 | 0.556 | 0.0382 |
| `jepa_cosine` | 0.8523 | 0.0434 | 0.001284 | 2633.5 | 0.535 | 0.0420 |
| `jepa_no_calibration` | 0.8564 | 0.0369 | 0.001236 | 2631.6 | 0.528 | 0.0452 |
| `latent_regression` | 0.8603 | 0.0540 | 0.002064 | 3106.8 | 0.590 | 0.0607 |
| `supervised_same_arch` | 0.8481 | 0.0543 | 0.001551 | 2681.1 | 0.576 | 0.0519 |
