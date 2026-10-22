# JEPA-Based LLM Router

> A self-supervised routing system that selects the best Large Language Model (LLM) for each query — using **Joint Embedding Predictive Architecture (JEPA)** to learn powerful query representations with minimal labelled data.

---

## Table of Contents

1. [Motivation](#motivation)
2. [What is JEPA?](#what-is-jepa)
3. [The Routing Problem](#the-routing-problem)
4. [Architecture Deep Dive](#architecture-deep-dive)
5. [Training Pipeline](#training-pipeline)
6. [Decision Rule](#decision-rule)
7. [Metrics](#metrics)
8. [Baselines](#baselines)
9. [Synthetic World (Data)](#synthetic-world-data)
10. [Experiments](#experiments)
11. [Project Structure](#project-structure)
12. [Setup & Usage](#setup--usage)
13. [Key Design Choices](#key-design-choices)
14. [Results Interpretation](#results-interpretation)

---

## Motivation

Running a large frontier LLM (e.g. GPT-4) on every query is expensive. Many queries — factual lookups, simple summarizations — are perfectly handled by a small, cheap model. The goal of **LLM routing** is:

> **Given a query, pick the cheapest model whose quality is "good enough".**

The hard part: you don't know quality until after the model has already responded. A router must **predict quality before seeing the response**.

Most existing routers are fully supervised — they need thousands of human judge scores (quality labels). This project proposes using **JEPA** to learn from *unlabelled* response logs and only fine-tune on a small labelled subset.

---

## What is JEPA?

JEPA stands for **Joint Embedding Predictive Architecture**, introduced by Yann LeCun's group (originally for vision — I-JEPA). The key insight is:

> Instead of reconstructing inputs in pixel space (like an autoencoder), predict **latent representations** of masked or missing information. This forces the model to learn *abstract, semantic* structure rather than low-level noise.

In the original vision setting, an image encoder sees some patches and predicts the embeddings of hidden patches. Applied here:

| Vision JEPA | This Router |
|---|---|
| Context = visible image patches | Context = query text embedding |
| Target = hidden image patch embeddings | Target = (query + response) embedding |
| Predictor = predict hidden patch latents | Predictor = predict "what response will look like" for model M |

The model never reconstructs the raw response text — it only works in **latent embedding space**, making it far more tractable.

---

## The Routing Problem

**Inputs at routing time (before any LLM call):**
- `q` — a dense embedding of the user query (shape `[N, D_Q]`, here `D_Q=32`)

**Available at training time (from historical logs):**
- `R` — response embeddings from each model (shape `[N, M, D_R]`, `D_R=16`)
- `Q` — judge quality scores in `[0, 1]` per (query, model) pair — **expensive to obtain**

**Decision:** For each query, choose which of the M models to call, balancing **quality vs. cost**.

---

## Architecture Deep Dive

All model code lives in `models.py`. Parameters are plain Python dicts (JAX-style, no OOP state).

```
Query embedding q  ──► Context Encoder (E_ctx) ──► s_x  ─────────────────────┐
                                                                               ▼
Model embedding e_m ─────────────────────────────────► Predictor P ──► ŝ_y (predicted target latent)
                                                                               │
(Query + Response) ──► Target Encoder (E_tgt) ──► s_y ◄────── EMA ──────────┘
                                                      │
                                                      └──► JEPA Loss: ||ŝ_y - s_y||²
```

### Components

#### 1. `init_mlp(key, i, h, o)` — MLP Factory

Creates a 2-layer MLP with He initialization:
- Layer 1: `i → h` with GELU activation
- Layer 2: `h → o` (linear)

Returns a plain dict: `{w1, b1, w2, b2}`.

#### 2. `encode_ctx(P, q)` — Context Encoder

```python
def encode_ctx(P, q):
    d_r = P["ctx"]["w1"].shape[0] - q.shape[1]
    return mlp(P["ctx"], jnp.concatenate([q, jnp.zeros((q.shape[0], d_r))], -1))
```

Takes query embedding `q` and **zero-pads** the response dimensions. This masking is the JEPA trick — the encoder only sees the query, and zero-padding signals "response is unknown". Output `s_x` is a `D_lat`-dimensional context representation.

#### 3. `encode_tgt(P, q, r)` — Target Encoder

```python
def encode_tgt(P, q, r):
    return layer_norm(mlp(P["tgt"], jnp.concatenate([q, r], -1)))
```

Takes **both** query and response, producing a `D_lat` latent `s_y`. This encoder is **not trained directly** — it's updated via **Exponential Moving Average (EMA)** of the context encoder weights.

#### 4. `predict(P, q, m)` — Predictor

```python
def predict(P, q, m):
    sx = encode_ctx(P, q)
    sy_hat = mlp(P["pred"], jnp.concatenate([sx, P["emb"][m]], -1))
    return sx, sy_hat
```

The predictor takes the context latent `s_x` and a **learnable model embedding** `e_m` (one per LLM), and outputs `ŝ_y` — the predicted target latent *as if model m responded*.

The **model embeddings** `P["emb"]` (shape `[M, D_emb]`) are the router's internal representation of each LLM's "response style". They're learned end-to-end.

#### 5. `quality(P, q, m)` — Quality Head

A small MLP on top of the frozen JEPA latents:
```
[s_x || ŝ_y] → Quality Head → sigmoid → score in [0, 1]
```
This head is trained on a small labelled subset (Stage 2). The JEPA encoder is frozen here, so it needs very few labels.

#### 6. `energy(P, q, m)` — Energy Head

```python
def energy(P, q, m):
    return mlp(P["eh"], jnp.concatenate([encode_ctx(P, q), P["emb"][m]], -1))[:, 0]
```

Predicts the **JEPA prediction error** `||ŝ_y - s_y||²` from context + model embedding alone — without needing a response. This serves as an **uncertainty signal**: high energy = the router is unsure about this (query, model) pair → escalate to a larger model.

#### 7. `vicreg(z)` — Anti-Collapse Regularizer

```python
def vicreg(z, eps=1e-4):
    z = z - z.mean(0)
    std = jnp.sqrt(z.var(0) + eps)
    var_loss = jax.nn.relu(1 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - jnp.diag(jnp.diag(cov))
    return var_loss + (off ** 2).sum() / z.shape[1]
```

A JEPA/SSL failure mode is **representation collapse** — all queries map to the same latent. VICReg prevents this by:
- **Variance term**: forces each latent dimension's std ≥ 1 (no dead dimensions)
- **Covariance term**: penalizes off-diagonal covariance (pushes dimensions to be uncorrelated)

#### 8. `latent_diagnostics(z)` — Collapse Monitor

Returns:
- **Mean per-dim std**: should stay > 0.5 during training
- **Effective rank**: `exp(H(singular value distribution))`, where H is entropy. Measures how many dimensions are actually used. Should be >> 1.

---

## Training Pipeline

All training logic lives in `train_jepa.py`. The optimizer is a from-scratch **Adam** (no external libraries needed beyond JAX).

### Stage 0: Adam Optimizer

```python
def adam_init(p)   # → {m, v, t}  (moment estimates)
def adam_update(p, g, st, lr, wd)  # → updated params + state
```

Pure-functional Adam with weight decay. The generic `fit_params` function runs minibatch Adam for any loss function.

### Stage 1: Self-Supervised JEPA Pre-Training

```
Requires: query embeddings q, response embeddings R (NO quality labels)
Trains:   Context Encoder, Predictor, Model Embeddings
Frozen:   Target Encoder (updated via EMA only)
```

**Loss:**
```python
def stage1_loss(tr, aux, qb, mb, rb):
    sx, sy_hat = predict(P, qb, mb)
    sy = stop_gradient(encode_tgt(P, qb, rb))   # EMA target, no gradient
    return MSE(sy_hat, sy) + λ * (VICReg(sx) + VICReg(sy_hat))
```

Key detail: `stop_gradient` on `s_y` — the target encoder's output is treated as a fixed regression target. The gradient only flows into the context encoder and predictor. This mirrors BYOL/I-JEPA training.

**EMA Update** (after every minibatch):
```python
tgt = τ * tgt + (1 - τ) * ctx    # τ = 0.99
```
The target encoder slowly tracks the context encoder, providing stable training targets.

**Data Format**: queries are expanded so each query appears once per model (`to_rows`), giving `N * M` training rows. With 2000 queries and 3 models, Stage 1 trains on 6000 (query, model, response) triplets.

### Stage 1b: Energy Head Fitting

After Stage 1 is done, JEPA errors are computed for every (query, model) pair in the training set. The energy head is then trained to **regress these errors** from the context latent + model embedding (no response needed at inference):

```
(s_x || e_m) → Energy MLP → log(JEPA error + ε)
```

### Stage 2: Quality Head (Label-Efficient)

```
Requires: a SMALL labelled subset (e.g., 30–1000 query-level judge scores)
Trains:   Quality Head only (JEPA encoder is FROZEN)
```

Because JEPA already produced good latent representations, the quality head only needs to be a simple regression on top of them. This is the **core hypothesis**: JEPA transfers well, requiring 10–30x fewer labels than a from-scratch supervised approach.

```python
feats = [sx || sy_hat]   # both produced by the frozen JEPA encoder
quality_head → sigmoid → predicted judge score
```

### Stage 4: Adapting an Unseen Model

```
Requires: k samples from a NEW, previously-unseen LLM (k can be as small as 5)
Trains:   ONE new embedding vector. Everything else frozen.
```

```python
def adapt_new_model(model, q_k, r_k, y_k, steps=300):
    # Initialize new embedding as mean of existing embeddings
    par = fit_params(adapt_loss, {"e": P["emb"].mean(0)}, ...)
    new.P["emb"] = concat([P["emb"], new_embedding])
```

The `adapt_loss` combines JEPA latent prediction loss + quality prediction loss, both using the frozen backbone. This is extremely parameter-efficient — one `D_emb=16`-dimensional vector is learned.

---

## Decision Rule

At inference, the router uses the **quality-cost trade-off** controlled by a scalar λ:

```python
def choose(q_hat, cost, lam):
    return argmax(q_hat - lam * cost, axis=1)
```

- `q_hat[i, m]` = predicted quality of model `m` on query `i`
- `cost[m]` = normalized cost of model `m`
- `lam` = cost sensitivity (higher → prefer cheaper models)

By sweeping λ from 0 to 1.5, you trace the **Pareto frontier** of the quality-cost trade-off.

---

## Metrics

Defined in `evaluate.py`:

### Regret (headline metric)
```
regret = E_query[ max_m(quality_m - λ·cost_m) - (quality_chosen - λ·cost_chosen) ]
```
Averaged over λ ∈ {0.1, 0.3, 0.6}. **Lower is better.** Measures the utility gap to a perfect oracle that knows true quality before calling any model.

### Quality at Budget
```
quality_at_budget(curve, B) = max quality achievable at average cost ≤ B
```
Read from the Pareto curve at a given cost budget (e.g., 0.30 = 30% of the most expensive model's cost).

### Pareto Curve
A set of (cost, quality) points produced by sweeping λ. Used for visual comparison of methods.

---

## Baselines

Defined in `baselines.py`:

### KNN Router
`KNeighborsRegressor` on query embeddings. For each test query, finds k nearest training queries and averages their quality scores. Simple, non-parametric, requires labelled data.

### MLP Router
A 2-hidden-layer MLP trained end-to-end on quality labels:
```
query → [128 → 64] → M quality scores
```
Shared trunk with per-model output heads. No JEPA pre-training — fully supervised.

**New model extension**: `new_head(q_k, y_k)` freezes the trained trunk and trains only a linear head on k samples of the new model — the MLP's version of the JEPA embedding adaptation.

### Supervised Same-Arch (Ablation)
Identical architecture to the JEPA router but trained entirely on quality labels without JEPA pre-training. This is the direct ablation that isolates the benefit of JEPA's self-supervised stage.

### Random Router
Picks models uniformly at random. A lower bound.

### Oracle
Knows the true quality scores at routing time. An upper bound.

---

## Synthetic World (Data)

Since real routing datasets (RouterBench, etc.) require API calls and downloads, this project uses a **parametric synthetic world** in `data.py` whose ground truth is fully known — ideal for controlled experiments.

### World Structure

**5 Task Types**: `factual_qa, summarization, code, math, creative`

**4 LLMs** with known capability matrices:
```
                fact  summ  code  math  creative
small-8B:      [0.90, 0.80, 0.25, 0.15, 0.60]
mid-70B:       [0.95, 0.90, 0.60, 0.50, 0.80]
large-frontier:[0.98, 0.95, 0.92, 0.90, 0.92]
new-code-mid:  [0.90, 0.85, 0.90, 0.55, 0.50]  ← held-out for E3
```

**Relative Costs**: `[1.0, 4.0, 15.0, 6.0]` — large frontier is 15× more expensive than small.

### Query Generation

Each query has:
- **Task type** `t` ∈ {0..4} (uniformly sampled)
- **Difficulty** `d` ∈ [0.1, 0.9]

**Quality formula**:
```
quality(model m, task t, difficulty d) = sigmoid(7 * (capability[m, t] - d) + 1) + noise
```
A model's quality drops sharply when the query's difficulty exceeds its capability for that task.

**Query embedding** `q` (shape `[D_Q=32]`):
```
q = task_cluster_center[t] + difficulty_direction * (d - 0.5) + gaussian_noise
```
Queries of the same type cluster together; difficulty varies along a fixed linear direction.

**Response embedding** `r[m]` (shape `[D_R=16]`):
```
r[m] = 0.8 * task_style + 0.5 * model_style + 2.0 * (quality - 0.5) * quality_direction + noise
```
Better responses look different from worse ones in embedding space, which the JEPA encoder learns to exploit.

### Data Split

```python
train = generate(world, 2000, seed=100)   # 2000 queries × 4 models = 8000 logs
test  = generate(world, 2000, seed=200)   # held-out
train, test = standardize(train, test)    # z-score with TRAIN statistics only
```

---

## Experiments

All experiments run in `run_experiments.py`:

### E1: Cost-Quality Pareto (Full Labels)
Trains all methods with the full labelled dataset. Plots the Pareto frontier for each method.
- **Expected winner**: JEPA router (better representations → better quality prediction → better routing)

### E2: Label Efficiency (Main Hypothesis)
Trains each method with `n ∈ {30, 100, 300, 1000, 2000}` labelled queries.
- **Key question**: At what `n` does JEPA match the fully-supervised MLP baseline?
- **Expected finding**: JEPA with 30–100 labels ≈ MLP with 1000+ labels

### E3: Unseen Model Onboarding
Adapts the JEPA router to the held-out `new-code-mid` model using only `k ∈ {5, 20, 50, 200}` samples.
Compares against:
- MLP with frozen trunk + new linear head
- kNN on the k samples
- Ignoring the new model entirely
- **Expected finding**: JEPA embedding adaptation achieves lowest regret fastest because it reuses the trained backbone.

### E4: Energy-Based Escalation
Tests whether the energy head's uncertainty signal can be used to selectively escalate queries to the large (expensive) model.

Protocol: set λ=0.3, pick choices, sort by energy (descending), escalate top X% to `large-frontier`.

```
escalate 0%  → cheap but sometimes low quality
escalate 50% by energy → pays more cost but quality jumps
escalate 50% randomly → pays same cost, lower quality gain
```
**Expected finding**: Escalating by energy > escalating randomly (energy correctly identifies the hard queries).

---

## Project Structure

```
JEPA/
├── models.py          # JEPA architecture: encoders, predictor, heads, VICReg
├── train_jepa.py      # Adam optimizer, Stage 1/1b/2/Adapt training stages
├── data.py            # Synthetic routing world: task types, capability, data generation
├── baselines.py       # KNN router, MLP router, new-model head extension
├── evaluate.py        # Decision rule (argmax), regret, Pareto, quality@budget
├── run_experiments.py # E1–E4 experiments, result aggregation, figure generation
└── README.md          # This file
```

After running experiments, the following are created:
```
├── results.json       # Aggregated metrics across seeds
└── figures/
    ├── fig1_pareto.png          # E1: cost-quality Pareto curves
    ├── fig2_label_efficiency.png # E2: regret vs. number of labels
    ├── fig3_new_model.png        # E3: unseen model adaptation
    └── fig4_diagnostics.png     # E4: escalation + Stage-1 training curves
```

---

## Setup & Usage

### Requirements

```bash
pip install jax jaxlib numpy matplotlib scikit-learn
```

> **Note**: For CPU-only JAX on Windows, use:
> ```bash
> pip install jax[cpu]
> ```

### Running Experiments

```bash
# Full run (3 seeds, ~5–10 min on CPU):
python run_experiments.py

# Quick smoke test (1 seed, reduced data):
python run_experiments.py --quick
```

### Using the Router Programmatically

```python
import numpy as np
import data as D
import train_jepa as T
from models import JEPARouter

# 1. Generate / load your data
world = D.World(seed=0)
tr, te = D.standardize(D.generate(world, 2000, 100), D.generate(world, 500, 200))

# 2. Build and train
router = JEPARouter(n_models=3, d_q=D.D_Q, d_r=D.D_R)
T.stage1_pretrain(router, tr["q"], tr["R"][:, :3], epochs=30)
T.fit_energy(router, tr["q"], tr["R"][:, :3])
T.stage2_quality(router, tr["q"][:100], tr["Q"][:100, :3])  # only 100 labels!

# 3. Route at inference
q_test = te["q"][:10]                        # 10 test queries
scores = router.quality_all(q_test)          # shape (10, 3) — predicted quality per model
costs = D.COST_NORM[:3]
lam = 0.3                                    # cost sensitivity
chosen = (scores - lam * costs).argmax(1)    # one model index per query
print("Chosen models:", [D.MODEL_NAMES[m] for m in chosen])

# 4. Add a new model later (k=20 samples)
q_k, r_k, y_k = tr["q"][:20], tr["R"][:20, 3], tr["Q"][:20, 3]
router_extended = T.adapt_new_model(router, q_k, r_k, y_k)
# router_extended now routes across 4 models
```

---

## Key Design Choices

| Choice | Rationale |
|---|---|
| **JAX + pure-functional params** | Enables `jax.jit` / `jax.grad` on arbitrary param dicts without boilerplate; easy to copy/freeze subsets |
| **EMA target encoder (τ=0.99)** | Avoids bootstrapping instability; target provides stable regression labels without a contrastive negative mining strategy |
| **Zero-pad masking for context** | Feeds the context encoder the same input shape as the target encoder but signals "no response seen"; simpler than separate architectures |
| **VICReg anti-collapse** | Variance + covariance regularizer prevents all latents collapsing to a single point — a common SSL failure mode; no negative pairs required |
| **Learnable model embeddings** | Each LLM is represented as a `D_emb=16` vector; routing to a new model only requires learning this vector (16 parameters vs. retraining the entire network) |
| **Energy head as uncertainty** | JEPA's prediction error naturally measures epistemic uncertainty about (query, model) pairs; repurposed as an inference-time escalation signal |
| **Frozen backbone for Stage 2** | Quality labels are expensive; freezing the JEPA backbone means Stage 2 is a simple regression, not a deep network — regularizes heavily and reduces overfitting on small labelled sets |
| **Synthetic world with known ground truth** | Allows exact verification of learned routing priorities (does the router prefer `large-frontier` on math queries? Yes) without expensive LLM API usage |

---

## Results Interpretation

### Reading `results.json`

```json
{
  "E1": {
    "JEPA router": {"regret": [mean, std], "q_at_30": [mean, std], ...},
    "MLP router": {...},
    ...
  },
  "E2": {
    "JEPA (stage1 unlabeled + stage2)": {
      "30":  [mean_regret, std_regret],   // trained on 30 labels
      "100": [...],
      ...
    }
  },
  "E3": { ... },
  "E4": { "energy": {"0": [quality, cost], "0.05": [...], ...}, "random": {...} }
}
```

### What Good Results Look Like

- **E1**: JEPA router's Pareto curve should dominate or match supervised baselines
- **E2**: JEPA's regret at `n=100` should ≈ MLP's regret at `n=1000`
- **E3**: JEPA embedding adaptation at `k=20` should beat kNN at `k=200`
- **E4**: The energy escalation curve should be above (higher quality) the random escalation curve at every cost level

---

## Theoretical Background

### Why JEPA for Routing?

Routing is a **transfer learning** problem: you have abundant unlabelled logs (query + response pairs) but few expensive quality annotations. JEPA is ideal because:

1. **Stage 1 is completely unsupervised** — uses all available historical logs
2. **Learned representations capture the right structure** — what task is this? how does model M respond to it?
3. **Stage 2 is low-dimensional regression** — a linear or shallow head on a frozen good embedding generalizes from few examples
4. **Model embeddings enable continual adaptation** — adding model N+1 doesn't require retraining; only one new vector is added

### Connection to I-JEPA (Vision)

| I-JEPA (Vision) | LLM Router |
|---|---|
| Mask image patches | Mask response (zero-pad) |
| Predict hidden patch embeddings | Predict response latent per model |
| Context encoder sees unmasked patches | Context encoder sees query only |
| Target encoder = EMA copy | Target encoder = EMA copy |
| Predictor is conditioned on mask position | Predictor is conditioned on model embedding |
| No pixel reconstruction | No text reconstruction |

The core principle is identical: **predict in latent space, not input space**.

---

*Built with JAX · Inspired by I-JEPA (Assran et al., 2023) · LLM routing framing inspired by RouterBench*
