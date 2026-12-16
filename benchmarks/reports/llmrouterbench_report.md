# JEPA-LLM-Router on Official LLMRouterBench (`arXiv:2601.07206`)

- **Completed UTC:** `2026-12-16T14:18:25.149764+00:00` | **Git:** `4b72287` | **Wall Time:** `501.7s`
- **Datasets:** `arcc, arenahard_coding, winogrande` | **Models:** `20` common LLMs | **Unique Queries:** `660` (`13200` pairs)
- **Seeds:** `[0, 1, 2]` | **Leakage Guard:** Prompt-group & dataset-stratified splits; `pretrain`-only scalers; pre-invocation predicted costs.

## 1. Performance-Oriented Setting

| Method | AvgAcc (↑) | Gain@R (↑) | Gain@B (↑) | Gap@O (↓) | Holm p-adj (vs JEPA-SIGReg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Oracle` | 0.8232 ± 0.0306 | +0.3005 | +0.1591 | -0.0000 | p=3.75e-09 (d=-0.54) |
| `JEPA-SIGReg` | 0.6162 ± 0.0537 | +0.0934 | -0.0480 | 0.2071 | ref |
| `JEPA-VICReg` | 0.6035 ± 0.0457 | +0.0808 | -0.0606 | 0.2197 | p=1.00e+00 (d=+0.04) |
| `JEPA-NoEMA` | 0.6061 ± 0.0758 | +0.0833 | -0.0581 | 0.2172 | p=1.00e+00 (d=+0.03) |
| `Avengers` | 0.6263 ± 0.0504 | +0.1035 | -0.0379 | 0.1970 | p=1.00e+00 (d=-0.03) |
| `Avengers-Pro` | 0.6263 ± 0.0504 | +0.1035 | -0.0379 | 0.1970 | p=1.00e+00 (d=-0.03) |
| `EmbedLLM-MF` | 0.5657 ± 0.0463 | +0.0429 | -0.0985 | 0.2576 | p=5.72e-01 (d=+0.14) |
| `RouterDC` | 0.5227 ± 0.0273 | -0.0000 | -0.1414 | 0.3005 | p=2.46e-02 (d=+0.21) |
| `GraphRouter` | 0.6061 ± 0.0525 | +0.0833 | -0.0581 | 0.2172 | p=1.00e+00 (d=+0.03) |
| `FrugalGPT` | 0.5606 ± 0.0660 | +0.0379 | -0.1035 | 0.2626 | p=5.60e-01 (d=+0.13) |
| `FrozenEmb-Ridge` | 0.5934 ± 0.0537 | +0.0707 | -0.0707 | 0.2298 | p=1.00e+00 (d=+0.06) |
| `Sup-Transformer` | 0.6288 ± 0.0606 | +0.1061 | -0.0354 | 0.1944 | p=1.00e+00 (d=-0.03) |
| `LRB-BestSingle` | 0.6641 ± 0.0374 | +0.1414 | -0.0000 | 0.1591 | p=7.51e-01 (d=-0.13) |
| `LRB-Random` | 0.5227 ± 0.0673 | -0.0000 | -0.1414 | 0.3005 | p=2.46e-02 (d=+0.21) |

## 2. Performance–Cost Trade-Off Setting

| Method | PerfGain vs BestSingle (↑) | CostSave vs BestSingle (↑) | ParetoDist (↓) | Utility Regret (↓) |
| --- | ---: | ---: | ---: | ---: |
| `Oracle` | +0.1591 | 100.0% | 0.1661 | 0.0000 |
| `JEPA-SIGReg` | -0.0379 | N/A (below BestSingle) | 0.5357 | 0.2228 |
| `JEPA-VICReg` | -0.0556 | N/A (below BestSingle) | 0.3665 | 0.2279 |
| `JEPA-NoEMA` | -0.0480 | N/A (below BestSingle) | 0.2514 | 0.2183 |
| `Avengers` | -0.0177 | 76.7% | 0.1714 | 0.1853 |
| `Avengers-Pro` | -0.0025 | 100.0% | 0.0704 | 0.1853 |
| `EmbedLLM-MF` | -0.0758 | N/A (below BestSingle) | 0.1292 | 0.2609 |
| `RouterDC` | -0.1313 | N/A (below BestSingle) | 0.3137 | 0.3124 |
| `GraphRouter` | -0.0505 | -18.1% | 0.5307 | 0.2231 |
| `FrugalGPT` | -0.0985 | N/A (below BestSingle) | 0.3060 | 0.2694 |
| `FrozenEmb-Ridge` | -0.0556 | N/A (below BestSingle) | 0.2350 | 0.2205 |
| `Sup-Transformer` | -0.0152 | 60.9% | 0.2860 | 0.1955 |
| `LRB-BestSingle` | +0.0101 | 66.7% | 0.3324 | 0.1595 |
| `LRB-Random` | -0.1338 | N/A (below BestSingle) | 0.3714 | 0.3036 |

## Visualizations

![LLMRouterBench Performance](figures/llmrouterbench_performance.png)

![LLMRouterBench Pareto](figures/llmrouterbench_pareto.png)
