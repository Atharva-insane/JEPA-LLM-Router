# JEPA-LLM-Router: Research Specification

**Status:** Milestone 1 (Specification & Architecture)  
**Legacy Reference:** [`legacy/`](../legacy/) (original JAX prototype preserved verbatim)

---

## 1. Executive Summary & Scientific Stance

This project investigates **model-conditioned Joint Embedding Predictive Architectures (JEPA)** for **cost-aware, uncertainty-calibrated LLM routing**.

Rather than treating JEPA as a guaranteed improvement over supervised or frozen-embedding routers, this research program treats every claimed advantage as a **falsifiable empirical hypothesis**. Our goal is to determine *whether*, *when*, and *why* predicting response representations in latent space improves:
1. Routing representation quality,
2. Label efficiency when human/judge quality scores are scarce,
3. Few-shot / unsupervised / zero-shot onboarding of unseen LLMs, and
4. Uncertainty-aware quality–cost–latency trade-offs.

If controlled baselines (e.g., frozen pretrained embeddings + Ridge/XGBoost/MLP, or ordinary latent regression without EMA/VICReg/SIGReg) match or outperform JEPA under specific regimes, we report those negative or conditional results transparently and diagnose the underlying mechanism.

---

## 2. Audit of the Legacy Prototype

An exhaustive inspection of [`legacy/`](../legacy/) revealed eight foundational limitations that invalidate scientific conclusions if left uncorrected:

| # | Legacy Component | Observed Defect | Scientific Consequence |
|---|---|---|---|
| 1 | [`legacy/data.py`](../legacy/data.py) | Quality $Q$ is linearly injected into response embeddings: $R = 0.8 v_{\text{task}} + 0.5 v_{\text{model}} + 2.0(Q - 0.5) u_q + \epsilon$. | Response embeddings trivially encode $Q$ along a single unit vector $u_q$, creating an artificial shortcut for JEPA pretraining that does not hold in real LLM responses where style, verbosity, and correctness are distinct factors. |
| 2 | [`legacy/data.py`](../legacy/data.py) | Toy 32D/16D Gaussian embeddings; no real text, no token counts, no latency, no rate limits, no version/task/covariate shifts, single capability matrix. | Cannot test pretrained semantic encoders (e.g., BGE-base), real pricing, or OOD/shift robustness. |
| 3 | [`legacy/data.py`](../legacy/data.py) | Arbitrary normalized costs $\text{COSTS}/\max(\text{COSTS})$ without input/output token pricing or latency. | Cannot evaluate realistic budget constraints, token-length variability, or SLA latency bounds. |
| 4 | [`legacy/models.py`](../legacy/models.py) | `encode_ctx` zero-pads `[q, 0]` into a 2-layer MLP shared in shape with `encode_tgt([q, r])`. | Input zero-padding conflates missing response dimensions with zero-valued response features and restricts encoder modularity. |
| 5 | [`legacy/models.py`](../legacy/models.py) | Deterministic point predictor $\hat{s}_y = P(s_x, e_m)$ only. | Cannot capture multi-modal valid responses or response variability (aleatoric uncertainty). |
| 6 | [`legacy/train_jepa.py`](../legacy/train_jepa.py) | `fit_energy` fits `eh` to *in-sample* training JEPA prediction error $\log(\|\hat{s}_y - s_y\|^2 + \epsilon)$ and treats it as epistemic uncertainty. | Equates residual training regression error with epistemic uncertainty; misses OOD covariate shift, model disagreement, and aleatoric ambiguity; in-sample errors underestimate test errors. |
| 7 | [`legacy/train_jepa.py`](../legacy/train_jepa.py) | `stage2_quality` and `adapt_new_model` lack separate validation, calibration, and held-out onboarding test protocols; `adapt_new_model` requires labelled $y_k$. | No conformal/held-out calibration; no comparison of zero-shot metadata or unsupervised $(q, r)$ onboarding vs. few-shot supervised onboarding. |
| 8 | [`legacy/evaluate.py`](../legacy/evaluate.py) | Only unconstrained $\arg\max_m (\hat{y}_m - \lambda c_m)$ across 3 $\lambda$ values; no CIs, no calibration metrics, no OOD metrics, no statistical tests. | Insufficient for rigorous cost/quality/latency constrained routing, abstention, cascade escalation, or hypothesis testing. |

---

## 3. Formal Research Hypotheses & Falsification Criteria

### H1: Predictive Representation Learning Improves Routing Representations
- **Claim:** Pretraining a context encoder $E_\theta$ and model-conditioned predictor $P_\psi$ to predict EMA target response latents $s_y = E_{\bar{\theta}}(q, r)$ produces representations $(s_x, \hat{s}_y)$ whose downstream routing regret is lower than:
  - (a) the identical architecture trained purely end-to-end on quality labels (`SupervisedSameArch`), and
  - (b) ordinary latent regression without EMA/stop-gradient/anti-collapse regularization.
- **Controlled Confounders:** Same pretrained text backbone (e.g., frozen vs. fine-tuned BGE-base), identical parameter budget, identical labelled subset $D_{\text{label}}$.
- **Falsification:** H1 is refuted (or scoped) if `SupervisedSameArch` or `FrozenEmbedding + Ridge/MLP` achieves equal or lower regret across $\ge 3$ independent worlds/datasets within 95% bootstrap CIs.

### H2: JEPA Reduces the Number of Quality Labels Required
- **Claim:** When unlabelled $(q, m, r)$ execution logs are abundant ($N_{\text{unlab}} \gg N_{\text{label}}$), Stage-1 JEPA pretraining lowers the label complexity curve $\text{Regret}(N_{\text{label}})$ for $N_{\text{label}} \in \{20, 50, 100, 300, 1000\}$ relative to supervised baselines trained only on $D_{\text{label}}$.
- **Key Scientific Question:** Does this hold when response embeddings do *not* linearly inject quality $Q$, i.e., when quality correlates only subtly with semantic correctness, completeness, refusal, or reasoning structure?
- **Falsification:** H2 is refuted if unsupervised JEPA representations fail to capture quality-relevant variance (measured by linear/MLP probe $R^2$ and Stage-2 regret) unless response logs exhibit quality-correlated structure.

### H3: JEPA Facilitates Few-Shot & Unsupervised Onboarding of Unseen LLMs
- **Claim:** Conditioning a pretrained JEPA predictor on model representations $e_m$ enables onboarding an unseen LLM $m_{\text{new}}$ from metadata (zero-shot), unlabelled $(q, r)$ pairs (unsupervised), or $k$ labelled examples (few-shot) with lower regret than adapting a supervised frozen-trunk head or kNN baseline.
- **Falsification:** H3 is refuted if a frozen pretrained query encoder + new linear/Ridge/MLP head or metadata-conditioned supervised baseline matches or beats JEPA adaptation across $k \in \{0, 5, 20, 50, 200\}$.

### H4: Uncertainty-Aware Routing Improves the Quality–Cost Trade-Off
- **Claim:** Decomposing uncertainty into predictive (aleatoric), epistemic, and OOD components—and calibrating them via held-out split conformal prediction / calibration—improves selective routing, cascaded escalation, abstention, and risk-constrained Pareto frontiers over deterministic point-prediction routing and raw JEPA prediction error.
- **Falsification:** H4 is refuted if risk-aware / conformal / ensemble-uncertainty routing yields no statistically significant improvement in AURC, constrained regret, or failure avoidance over deterministic routing or random escalation at matched cost.

---

## 4. Mathematical Formulation

### 4.1 Problem Setting & Observables
Let $\mathcal{Q}$ be the query space, $\mathcal{M} = \{1, \dots, M\}$ be the candidate LLM pool, and $\mathcal{R}$ be the response space.
- **Pre-invocation observables** (available at routing time): query text $q \in \mathcal{Q}$, optional query features $x_q$, and candidate model profiles $\phi_m$ (pricing, architecture/parameter metadata, context window, availability, rate limit, or historical behavioural summary).
- **Post-invocation observables** (available only in historical training logs): generated response $r \in \mathcal{R}$, token counts $(T_{\text{in}}, T_{\text{out}})$, wall-clock latency $\ell_m(q)$, actual USD cost
  $$c_m(q) = \frac{T_{\text{in}}(q)}{1000}\, p_m^{\text{in}} + \frac{T_{\text{out}}(q, r)}{1000}\, p_m^{\text{out}},$$
  and optional quality label $y_m(q) \in [0, 1]$ with explicit provenance.

### 4.2 Leakage-Free Data Partitioning
Every dataset is partitioned strictly at the **query-group** and/or **temporal** level into disjoint splits:
$$\mathcal{D} = \mathcal{D}_{\text{pretrain}} \sqcup \mathcal{D}_{\text{train-sup}} \sqcup \mathcal{D}_{\text{val}} \sqcup \mathcal{D}_{\text{cal}} \sqcup \mathcal{D}_{\text{test}} \sqcup \mathcal{D}_{\text{onboard-train}} \sqcup \mathcal{D}_{\text{onboard-test}}.$$
All scalers, token/cost estimators, covariance matrices (Mahalanobis), and conformal quantiles are fitted exclusively on their permitted split ($\mathcal{D}_{\text{pretrain}} \cup \mathcal{D}_{\text{train-sup}}$ for feature/OOD statistics; $\mathcal{D}_{\text{cal}}$ for post-hoc calibration and conformal quantiles).

### 4.3 Model-Conditioned JEPA Architecture
1. **Pretrained Semantic Backbone:** $h_q = \Phi_{\text{text}}(q) \in \mathbb{R}^{d_{\text{text}}}$, $h_r = \Phi_{\text{text}}(r) \in \mathbb{R}^{d_{\text{text}}}$ (e.g., `BAAI/bge-base-en-v1.5`, L2-normalized pooled embeddings, configurable frozen or LoRA/partially fine-tuned).
2. **Context Encoder (Pre-Invocation Only):**
   $$s_x = E_\theta(h_q, x_q) \in \mathbb{R}^{d_z}.$$
3. **Target Encoder (EMA, Post-Invocation):**
   $$s_y = \text{LayerNorm}\big(E_{\bar{\theta}}(h_q, h_r)\big) \in \mathbb{R}^{d_z},$$
   where $\bar{\theta}$ tracks $\theta$ (or a compatible projection trunk) via an Exponential Moving Average schedule:
   $$\bar{\theta}_{t+1} = \tau_t \bar{\theta}_t + (1 - \tau_t)\theta_t, \qquad \tau_t \in [\tau_{\min}, \tau_{\max}] \subseteq [0, 1),$$
   with stop-gradient $\text{sg}(s_y)$ applied to all target representations. Note: when $E_\theta$ and $E_{\bar{\theta}}$ share the query projection block and $E_{\bar{\theta}}$ additionally includes a response projection adapter, EMA updates the shared backbone weights while keeping input signatures strictly separated (no zero-padding hack).
4. **Model Representation:** $e_m = M_\eta(m, \phi_m, \mathcal{B}_m) \in \mathbb{R}^{d_m}$, supporting:
   - Learned ID embeddings $e_m^{\text{id}}$,
   - Metadata embeddings $W_{\text{meta}}\phi_m$,
   - Behavioural embeddings $\frac{1}{|\mathcal{P}|}\sum_{q_p \in \mathcal{P}} g_{\text{beh}}(h_{q_p}, h_{r_{m, p}})$ on an unlabelled reference probe set $\mathcal{P}$,
   - Hybrid fusion of the above.
5. **Model-Conditioned Predictor:**
   - **Deterministic:** $\hat{s}_y = P_\psi(s_x, e_m) \in \mathbb{R}^{d_z}$ via Concat+MLP, FiLM ($\gamma(e_m) \odot h + \beta(e_m)$), or Conditional Transformer.
   - **Probabilistic:**
     - Heteroscedastic Gaussian: $\mathcal{N}(\mu_\psi(s_x, e_m), \text{diag}(\sigma_\psi^2(s_x, e_m)))$ or low-rank-plus-diagonal covariance $\Sigma = D + U U^\top$.
     - Mixture Density Predictor: $\sum_{k=1}^K \pi_k(s_x, e_m)\,\mathcal{N}(\mu_k(s_x, e_m), \text{diag}(\sigma_k^2(s_x, e_m)))$ to represent multiple valid response modes.
     - Deep Ensemble: $\{P_{\psi^{(e)}}\}_{e=1}^E$ trained from independent initializations/data bootstraps.

### 4.4 Training Objectives & Anti-Collapse Regularization
1. **Latent Prediction Losses:**
   - MSE: $\mathcal{L}_{\text{mse}} = \frac{1}{B}\sum_{i=1}^B \|\hat{s}_{y,i} - \text{sg}(s_{y,i})\|_2^2$
   - Cosine: $\mathcal{L}_{\text{cos}} = \frac{1}{B}\sum_{i=1}^B \big(1 - \frac{\langle \hat{s}_{y,i}, \text{sg}(s_{y,i})\rangle}{\|\hat{s}_{y,i}\|_2 \|\text{sg}(s_{y,i})\|_2 + \epsilon}\big)$
   - Probabilistic NLL: $\mathcal{L}_{\text{nll}} = -\frac{1}{B}\sum_{i=1}^B \log p_\psi(\text{sg}(s_{y,i}) \mid s_{x,i}, e_{m_i})$
2. **VICReg Anti-Collapse Regularizer:**
   $$\mathcal{L}_{\text{VIC}}(Z) = \lambda_{\text{var}}\frac{1}{d_z}\sum_{j=1}^{d_z}\max\big(0, \gamma - \sqrt{\text{Var}(Z_{\cdot, j}) + \epsilon}\big) + \lambda_{\text{cov}}\frac{1}{d_z}\sum_{a \neq b} C(Z)_{ab}^2,$$
   where $C(Z) = \frac{1}{B-1}\tilde{Z}^\top \tilde{Z}$ for batch-centered $\tilde{Z}$.
3. **SIGReg (Sketched Isotropic Gaussian Regularization):**
   Given $K$ unit random directions $\{u_k\}_{k=1}^K \subset \mathbb{S}^{d_z-1}$ and 1D projections $z_k = Z u_k \in \mathbb{R}^B$, compare the empirical characteristic function $\hat{\varphi}_k(t) = \frac{1}{B}\sum_{b=1}^B e^{i t z_{k,b}}$ against the standard normal characteristic function $\varphi_{\mathcal{N}(0,1)}(t) = e^{-t^2/2}$ using quadrature nodes $\{t_j, w_j\}_{j=1}^J$:
   $$\mathcal{L}_{\text{SIG}}(Z) = \frac{1}{K}\sum_{k=1}^K \sum_{j=1}^J w_j \left|\hat{\varphi}_k(t_j) - e^{-t_j^2/2}\right|^2.$$
   This drives the latent distribution toward an isotropic standard Gaussian $\mathcal{N}(0, I_{d_z})$ in $O(B d_z K)$ time without needing $B \gg d_z$ for full covariance estimation.
4. **Train/Inference Consistency for Quality & Ranking Heads:**
   Quality head $g_\omega(s_x, \hat{s}_y)$ is trained **strictly on predicted latents $\hat{s}_y$** (never ground-truth $s_y$) so the head encounters the exact predictor distribution seen at test time:
   $$\mathcal{L}_{\text{qual}} = \frac{1}{B}\sum_{i=1}^B \ell_{\text{BCE/MSE}}\big(g_\omega(s_{x,i}, \hat{s}_{y,i}), y_i\big),$$
   optionally paired with pairwise logistic ranking loss over model pairs $(m, m')$ on the same query:
   $$\mathcal{L}_{\text{rank}} = \sum_{(i, m, m'): y_{i,m} > y_{i,m'} + \delta} \log\Big(1 + \exp\big(-(\hat{y}_{i,m} - \hat{y}_{i,m'})/\tau_{\text{rank}}\big)\Big).$$

### 4.5 Uncertainty Decomposition & Calibration
We explicitly separate three distinct uncertainty quantities:
1. **Predictive (Aleatoric) Uncertainty $u_{\text{alea}}(q, m)$:** Expected predictive variance of the response latent or quality head across ensemble members, capturing multi-modality / inherent ambiguity in valid responses.
2. **Epistemic Uncertainty $u_{\text{epi}}(q, m)$:** Disagreement across ensemble members $\{P_{\psi^{(e)}}, g_{\omega^{(e)}}\}_{e=1}^E$ (variance of predicted quality $\text{Var}_e[\hat{y}_m^{(e)}(q)]$ and variance of predicted latent means $\frac{1}{d_z}\text{tr}(\text{Cov}_e[\mu^{(e)}(s_x, e_m)])$).
3. **OOD / Distribution-Shift Risk $u_{\text{ood}}(q)$:** Regularized Mahalanobis distance in training $s_x$ space:
   $$d_{\text{Maha}}(s_x) = \sqrt{(s_x - \hat{\mu}_x)^\top (\hat{\Sigma}_x + \lambda_{\text{shrink}} I)^{-1} (s_x - \hat{\mu}_x)},$$
   supplemented by cosine nearest-neighbor distance to $\mathcal{D}_{\text{train}}$.
4. **Conformal & Failure Calibration:** On held-out $\mathcal{D}_{\text{cal}}$, compute nonconformity scores $r_i = |y_i - \hat{y}_i| / \hat{\sigma}_i$ (or one-sided failure score $\hat{y}_i - y_i$) to obtain finite-sample $1-\alpha$ lower confidence bounds $\hat{y}^{\text{LCB}}_m(q)$, plus post-hoc Platt/temperature scaling of failure probabilities $P(\text{error} > \epsilon \mid u_{\text{alea}}, u_{\text{epi}}, u_{\text{ood}})$.

### 4.6 Cost-, Risk-, and Latency-Aware Routing Decision Rule
Given predicted quality $\hat{y}_m(q)$, lower confidence bound $\hat{y}^{\text{LCB}}_m(q)$, predicted USD cost $\hat{c}_m(q)$, predicted latency $\hat{\ell}_m(q)$, and provider availability $\mathcal{M}_{\text{avail}}(q)$:
1. **Feasible Set:**
   $$\mathcal{F}(q) = \big\{ m \in \mathcal{M}_{\text{avail}}(q) : \hat{c}_m(q) \le B_{\max},\ \hat{\ell}_m(q) \le L_{\max},\ \hat{y}^{\text{LCB}}_m(q) \ge Y_{\min} \big\}.$$
2. **Abstention:** If $\mathcal{F}(q) = \emptyset$ or $u_{\text{ood}}(q) > \tau_{\text{OOD}}$ or $\min_{m \in \mathcal{F}(q)} u_{\text{epi}}(q, m) > \tau_{\text{epi}}$, return `ABSTAIN` (or fallback policy).
3. **Selection:**
   $$m^*(q) = \arg\max_{m \in \mathcal{F}(q)} \Big[ \hat{y}_m(q) - \lambda_{\text{cost}}\,\hat{c}_m(q) - \lambda_{\text{risk}}\,u_{\text{total}}(q, m) - \lambda_{\text{lat}}\,\hat{\ell}_m(q) \Big].$$
4. **Cascaded Escalation:** Start with $m_1 = \arg\min_{m \in \mathcal{F}(q)} \hat{c}_m(q)$ if its confidence satisfies $P(\text{adequate} \mid q, m_1) \ge 1 - \delta$; otherwise escalate directly or post-hoc verify/escalate to a higher-tier model when uncertainty exceeds threshold.

---

## 5. Milestone Roadmap

1. **Milestone 1 (Current):** Research specification, legacy audit & preservation, modular package skeleton, config/reproducibility/checkpointing, legacy data-leakage audit.
2. **Milestone 2:** Data pipeline — rich multi-world synthetic generator (no quality-in-response leakage!), real dataset ingestion (RouterBench/JSONL/Parquet), group-aware & temporal splits, train-only preprocessing.
3. **Milestone 3:** PyTorch JEPA architecture — Hugging Face semantic encoder (`BAAI/bge-base-en-v1.5`), context/EMA target encoders, Concat/FiLM/Transformer predictors, model representations, VICReg/SIGReg/MSE/Cosine/probabilistic losses, collapse & probe diagnostics, Stage-1 ablations.
4. **Milestone 4:** Quality ranking heads, uncertainty decomposition (aleatoric/epistemic/OOD), conformal & failure calibration.
5. **Milestone 5:** Unseen-model onboarding (zero-shot metadata, unsupervised $(q, r)$, few-shot supervised) comparing embedding, projection, FiLM, LoRA, and supervised baselines.
6. **Milestone 6:** Full benchmark & ablation suite (12+ baselines, multi-seed, independent worlds, IID/label-efficiency/onboarding/shifts/OOD/Pareto, bootstrap CIs & paired tests).
7. **Milestone 7:** Production-grade routing engine (constraints, cascades, abstention, real pricing/rate-limits) and FastAPI inference API + client.
8. **Milestone 8:** Final research report (`docs/RESULTS.md`, updated `README.md`), reproducible benchmark scripts, and honest synthesis of Hypotheses H1–H4.
