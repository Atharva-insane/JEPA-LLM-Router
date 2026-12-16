# Experiment Report: h5_sigreg_calibrated_bce

- **Hypothesis:** Follow-up confirmatory test combining the two strongest ablation findings: SIGReg regularization with ranking_loss_weight=0.0 (calibrated BCE only) against default JEPA, Frozen Emb + Ridge, and Supervised Transformer across worlds.

- **Classification:** Confirmatory
- **Config Hash:** `48a08629b8bd` | **Git:** `4b72287`

| Method | Quality | Regret | Cost (USD) | Latency (ms) | Top-1 Acc | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jepa_sigreg_calibrated` | 0.8513 | 0.0279 | 0.000920 | 2397.5 | 0.542 | 0.0448 |
| `jepa` | 0.8441 | 0.0439 | 0.001330 | 2657.9 | 0.542 | 0.0398 |
| `supervised_transformer` | 0.8641 | 0.0311 | 0.001295 | 2624.5 | 0.639 | 0.0415 |
| `frozen_ridge` | 0.8743 | 0.0350 | 0.001729 | 2853.8 | 0.597 | 0.0373 |
