# JEPA-LLM-Router: System Architecture

## 1. Repository Layout (Post-Evolution Modular Architecture)

```text
JEPA/
├── legacy/                         # Original JAX prototype preserved verbatim
├── docs/                           # Architecture, research spec, decisions, protocol, failures
├── experiments/                    # Declarative experiment orchestration (Phase 3)
│   ├── configs/                    # YAML hypothesis experiment configs
│   ├── experiment.py               # ExperimentConfig schema & config hashing
│   ├── pipeline.py                 # 11-stage reproducible ExperimentPipeline
│   ├── results.py                  # Standardized BenchmarkResult & ExperimentReport
│   ├── runner.py                   # CLI runner for YAML/JSON experiments
│   └── m1_..m6_*.py                # Legacy milestone scripts (preserved)
├── benchmarks/                     # Comprehensive 6-suite benchmark framework (Phase 4)
│   ├── configs/                    # main, ablation, generalization, calibration, onboarding, efficiency
│   ├── results/                    # Raw .npz predictions & aggregated benchmark JSONs
│   ├── reports/                    # Auto-generated benchmark_report.md, failure_analysis.md & plots
│   └── run_benchmarks.py           # Unified YAML-driven benchmark executor
├── scripts/                        # Automation, report generation, & smoke testing (Phases 6-7)
│   ├── smoke_test.py               # 12-step end-to-end verification pipeline
│   ├── generate_tables.py          # Multi-seed Markdown table & completeness validator
│   ├── generate_plots.py           # 9 publication-quality figures from actual results
│   └── generate_benchmark_report.py
├── src/jepa_router/
│   ├── config.py                   # Validated ProjectConfig & sub-configs
│   ├── data/                       # Schemas, synthetic worlds, HF/real ingestion, splits, preprocessing
│   ├── registry/                   # Single-source-of-truth ModelRegistry, specs, versions, capabilities
│   ├── encoders/                   # Text encoders (BGE/Hashing), Context, EMA Target, ModelRepr
│   ├── models/                     # Unified JEPABackbone, probabilistic predictors, Quality & Cost/Latency heads
│   ├── losses/                     # MSE, Cosine, NLL, VICReg, SIGReg, ranking & latent diagnostics
│   ├── training/                   # Pretrainer (Stage 1), DownstreamTrainer (Stage 2), TrainingOrchestrator
│   ├── decision/                   # Predictor-agnostic ModelPrediction, utility functions, constraints, DecisionEngine
│   ├── inference/                  # RouterRuntime, RequestContext, ModelClient, ProviderAdapters, ResponseLogger
│   ├── uncertainty/                # Decomposed aleatoric/epistemic/OOD, split conformal, failure calibrator
│   ├── onboarding/                 # Zero-shot, unsupervised (q, r), and few-shot (emb/FiLM/LoRA) adapters
│   ├── routing/                    # Backward-compatible facade delegating to decision/
│   ├── baselines/                  # 12 baselines (Random..SupervisedTransformer, LatentReg, SameArch)
│   ├── evaluation/                 # Pre-invocation metrics, Pareto, paired bootstrap + Holm/BH correction
│   ├── api/                        # FastAPI service wrapping inference/ & decision/
│   └── utils/                      # Seeding, SHA-256 fingerprints, ExperimentTracker, versioned checkpoints
└── tests/                          # Unit, leakage, gradient, collapse, phase-integration, & smoke tests
```

---

## 2. Layered Dependency Architecture

```mermaid
flowchart TB
    subgraph OfflineTraining["Offline Representation & Supervised Training"]
        DATA["data/ + registry/"] --> PRE["training/pretraining.py (Pretrainer)"]
        PRE -->|"JEPABackbone (EMA Target + Context + Predictor)"| DOWN["training/downstream.py (DownstreamTrainer)"]
        DOWN -->|"Quality + Cost/Latency + Calibrator + OOD"| CKPT["Versioned Checkpoint (.pt)"]
    end

    subgraph RuntimeInference["Online Predictor-Agnostic Routing & Feedback"]
        REQ["RequestContext (Query + Constraints)"] --> RT["inference/router.py (RouterRuntime)"]
        CKPT --> RT
        RT -->|"ModelPrediction (quality, unc, cost, latency, OOD)"| DEC["decision/ (DecisionEngine + Utility + Policies)"]
        DEC -->|"RoutingDecision"| CLI["inference/model_client.py + execution.py"]
        CLI -->|"ProviderAdapter (Simulated / Live API)"| LOG["inference/response_logger.py (Experience Logs)"]
    end

    LOG -.->|"Delayed Offline Re-Training (Strictly Post-Invocation)"| DATA
```

---

## 3. Core Architectural Contracts

1. **Unified `JEPABackbone` (`src/jepa_router/models/jepa.py`)**:
   - Exposes `encode_context(query, query_meta)`, `encode_target(query, response, query_meta)` (`@torch.no_grad()`), `encode_model(model_idx)`, `predict(context, model_repr)`, and unified `forward(batch)`.
   - Independent of downstream heads and routing policies.
2. **Strict Separation of Representation Learning & Downstream Training (`src/jepa_router/training/`)**:
   - `Pretrainer` optimizes Stage-1 latent prediction + EMA target momentum + collapse prevention (`VICReg`/`SIGReg`).
   - `DownstreamTrainer` trains quality/ranking/cost/latency heads **strictly on predicted latents $\hat{s}_y$**, never ground-truth $s_y$, guaranteeing exact train/inference distribution alignment.
3. **Predictor-Agnostic Decision Layer (`src/jepa_router/decision/`)**:
   - Consumes standardized `ModelPrediction` dataclasses independently of whether scores came from JEPA, Ridge, or a Transformer.
   - Separates utility scoring (`LinearRiskUtility`, `LCBRiskUtility`, `CostEfficiencyUtility`), hard constraints (`RoutingConstraints`), and execution policies (`ConstrainedUtilityPolicy`, `CascadeRoutingPolicy`).
4. **Centralized Registry (`src/jepa_router/registry/`)**:
   - Single source of truth for model pricing, availability, rate limits, versions, capability profiles, and cached onboarding representations.
5. **Pre-Invocation Benchmark Integrity**:
   - Neither JEPA nor any baseline receives test-query `cost_usd`, `latency_ms`, `response_text`, or `response_embedding` during pre-invocation routing decisions.
