# JEPA vs. RouteLLM on RouterBench 5-Shot GSM8K

- **Completed UTC:** `2026-12-19T21:40:25.128839+00:00` | **Git:** `dd77565` | **Wall Time:** `584.0s`
- **Dataset:** Official `withmartian/routerbench` (`routerbench_5shot.pkl`, `eval_name == 'grade-school-math'`, `N = 7450` problems, 3 seeds `[0, 1, 2]` with 80/20 prompt-disjoint splits).
- **Honest Recomputed List-Price Costs:** SentencePiece `MistralTokenizer.v1` (`$0.20 / $0.20` per 1M tokens) and `tiktoken` `cl100k_base` (`GPT-4`: `$10 / $30`; `GPT-3.5`: `$1 / $2`), computed directly on full 5-shot prompts + `|model_response`.

## Dataset Baseline Accuracy & Honest Cost Summary

| Model | Role | GSM8K Accuracy | Recomputed Mean Cost / Query | Mistral Right & LLM Wrong |
| --- | --- | ---: | ---: | ---: |
| `mistralai/mistral-7b-chat` | SLM | 0.4115 | \$0.000108 | — |
| `gpt-4-1106-preview` | LLM (Wide Gap) | 0.6588 | \$0.008547 | 544 (7.30%) |
| `gpt-3.5-turbo-1106` | LLM (Close Call) | 0.6048 | \$0.000526 | 608 (8.16%) |

## AIQ Table (Area Under Accuracy–Cost Pareto Frontier, Normalized Budget [c_SLM, c_LLM])

### Mistral-7B vs GPT-4-1106-preview

| Method | AIQ (↑) | AIQ Gain vs Random |
| --- | ---: | ---: |
| `Oracle` | 0.6118 ± 0.0019 | +0.0745 |
| `JEPA (Δŷ)` | 0.5387 ± 0.0026 | +0.0014 |
| `JEPA (Δŷ/Δĉ)` | 0.5414 ± 0.0017 | +0.0040 |
| `RouteLLM` | 0.5396 ± 0.0012 | +0.0022 |
| `Random` | 0.5373 ± 0.0005 | +0.0000 |

### Mistral-7B vs GPT-3.5-turbo-1106

| Method | AIQ (↑) | AIQ Gain vs Random |
| --- | ---: | ---: |
| `Oracle` | 0.5902 ± 0.0008 | +0.0787 |
| `JEPA (Δŷ)` | 0.5124 ± 0.0020 | +0.0009 |
| `JEPA (Δŷ/Δĉ)` | 0.5121 ± 0.0013 | +0.0007 |
| `RouteLLM` | 0.5130 ± 0.0028 | +0.0016 |
| `Random` | 0.5114 ± 0.0005 | +0.0000 |

## Cost–Accuracy Pareto Frontier

![GSM8K Pareto Frontier](figures/gsm8k_pareto_jepa_vs_routellm.png)
