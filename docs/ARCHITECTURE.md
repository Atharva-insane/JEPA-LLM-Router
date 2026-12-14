# JEPA-LLM-Router: System Architecture

## 1. Package Layout

```text
JEPA/
├── legacy/                     # Original JAX prototype preserved verbatim
│   ├── baselines.py
│   ├── data.py
│   ├── demo.py
│   ├── evaluate.py
│   ├── models.py
│   ├── README.md
│   ├── run_experiments.py
│   └── train_jepa.py
├── docs/
│   ├── RESEARCH_SPEC.md        # Hypotheses, math formulation, legacy audit
│   └── ARCHITECTURE.md         # Module design, data flow, anti-leakage contract
├── src/
│   └── jepa_router/
│       ├── __init__.py
│       ├── config.py           # Validated dataclass configs + JSON serialization
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── reproducibility.py  # Seeding + SHA-256 dataset/config fingerprints
│       │   ├── logging.py          # Structured JSONL + console experiment tracker
│       │   └── checkpoints.py      # Versioned checkpoints with fingerprint checks
│       ├── data/               # [M2] Schemas, synthetic worlds, real ingestion, splits
│       ├── encoders/           # [M3] HF BGE text, context, EMA target, model reprs
│       ├── models/             # [M3-M4] Predictors, probabilistic, quality/ranking heads
│       ├── losses/             # [M3-M4] MSE/Cos/VICReg/SIGReg/NLL/Ranking + probes
│       ├── uncertainty/        # [M4] Aleatoric, epistemic, OOD, conformal calibration
│       ├── onboarding/         # [M5] Zero-shot, unsupervised, few-shot (FiLM/LoRA/emb)
│       ├── routing/            # [M7] Cost/quality/latency/risk constraints, cascades
│       ├── baselines/          # [M6] Classical + neural + frozen + non-EMA baselines
│       ├── evaluation/         # [M6] Metrics, paired tests, bootstrap CIs, benchmarks
│       └── api/                # [M7] FastAPI service, schemas, client, model registry
├── experiments/                # Reproducible milestone & benchmark scripts
├── tests/                      # Unit, integration, leakage, and collapse tests
└── pyproject.toml
```

---

## 2. End-to-End Data & Representation Flow

```mermaid
flowchart LR
    Q["Query q + Metadata"] --> TE["Pretrained Text Encoder (BGE-base)"]
    TE -->|"h_q (frozen or adapted)"| CE["Context Encoder E_theta"]
    CE -->|"s_x"| PRED["Conditional Predictor P_psi"]
    M["Model Profile / Probe Logs"] --> ME["Model Encoder M_eta"]
    ME -->|"e_m"| PRED

    R["Response r (Train Logs Only)"] --> TE_R["Pretrained Text Encoder"]
    TE_R -->|"h_r"| TGT["EMA Target Encoder E_bar_theta"]
    TE -->|"h_q"| TGT
    TGT -->|"sg(s_y)"| LOSS["JEPA Loss (MSE / Cos / NLL + VICReg / SIGReg)"]
    PRED -->|"s_y_hat (or dist)"| LOSS

    PRED -->|"s_y_hat"| QH["Quality & Ranking Head g_omega"]
    CE -->|"s_x"| QH
    PRED -->|"dist / ensemble"| UNC["Uncertainty (Aleatoric + Epistemic)"]
    CE -->|"s_x"| OOD["OOD (Mahalanobis / kNN)"]

    QH --> ROUTE["Cost/Latency/Risk Routing Engine"]
    UNC --> ROUTE
    OOD --> ROUTE
```

---

## 3. Anti-Leakage Architectural Contract

1. **Strict Pre/Post-Invocation Separation:**
   - `ContextEncoder` and `QualityHead` interfaces accept only `(query_features, model_features)`. Passing response embeddings `h_r` or ground-truth `s_y` to `QualityHead` during training is prohibited by module signature and verified by unit tests.
2. **Split Provenance & Fingerprinting:**
   - Every `DatasetSplit` carries a deterministic `fingerprint` (SHA-256 of sorted `query_id`s, `model_id`s, and split tags).
   - `Preprocessor.fit()` accepts only the `train` split and stamps the fitted train fingerprint on the transform object.
   - `CheckpointMetadata` records `config_hash`, `train_fingerprint`, `cal_fingerprint`, and `schema_version` so test evaluations verify split non-overlap.
3. **Train/Inference Distribution Alignment:**
   - `QualityHead` and `Calibration` modules consume **predicted** latents $\hat{s}_y$ from `Predictor`, never ground-truth EMA targets $s_y$.
