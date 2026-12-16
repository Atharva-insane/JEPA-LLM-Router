# Reproducibility Guide

Every experiment and benchmark result in **JEPA-LLM-Router** is designed to be deterministically reproducible and traceable to exact configuration hashes, dataset fingerprints, Git commits, and versioned model checkpoints.

## 1. Environment Requirements

- Python >= 3.10 (verified on Python 3.14.2 CPU environment)
- Core packages defined in `pyproject.toml`: `numpy`, `scipy`, `pandas`, `scikit-learn`, `torch`, `transformers`, `pydantic`, `pyyaml`, `fastapi`, `uvicorn`, `matplotlib`.
- Install editable package:

```bash
pip install -e ".[dev]"
```

All benchmark experiments execute **100% offline** using deterministic synthetic worlds and `HashingTextEncoder` fallback when external Hugging Face weights are not cached locally.

## 2. Deterministic Controls & Provenance

- **Seeding (`seed_everything`)**: Sets `PYTHONHASHSEED`, Python `random`, `numpy.random`, `torch.manual_seed`, and enables `torch.use_deterministic_algorithms(True, warn_only=True)`.
- **Configuration Hashes**: Canonical SHA-256 hashes computed over sorted JSON representations (`compute_config_fingerprint`).
- **Dataset Fingerprints**: Content-addressed SHA-256 digest of records (`RoutingDataset.fingerprint`), verified by `load_checkpoint` against expected hashes.
- **Versioned Checkpoints**: Saved `.pt` payloads include `CheckpointMetadata` (`schema_version`, `config_hash`, `train_fingerprint`, `cal_fingerprint`, `seed`, `git_revision`, `created_utc`).
- **Raw Predictions Storage**: Per-query `.npz` files (`q_hat`, `q_true`, `cost_hat`, `cost_usd`, `latency_hat`, `latency_ms`, `per_query_regret`, `chosen_idx`, `unc_total`) are persisted independently of aggregated reports.

## 3. Exact Reproduction Commands

### End-to-End 12-Step Verification Smoke Test
```bash
python scripts/smoke_test.py
```

### Full Unit & Integration Test Suite
```bash
python -m pytest -v
```

### Run All 6 Benchmark Suites (`benchmarks/configs/*.yaml`)
```bash
python benchmarks/run_benchmarks.py --suite all
```
Or run suites individually (`main`, `ablations`, `generalization`, `calibration`, `onboarding`, `efficiency`):
```bash
python benchmarks/run_benchmarks.py --suite main
python benchmarks/run_benchmarks.py --suite ablations
python benchmarks/run_benchmarks.py --suite generalization
python benchmarks/run_benchmarks.py --suite calibration
python benchmarks/run_benchmarks.py --suite onboarding
python benchmarks/run_benchmarks.py --suite efficiency
```

### Run Standalone Hypothesis Configs (`experiments/configs/*.yaml`)
```bash
python experiments/runner.py --config experiments/configs/baseline_balanced.yaml
python experiments/runner.py --config-dir experiments/configs
```

### Regenerate Tables, 9 Publication Plots, and Reports
```bash
python scripts/generate_benchmark_report.py
```
Outputs are written to:
- `benchmarks/reports/benchmark_report.md`
- `benchmarks/reports/failure_analysis.md`
- `benchmarks/reports/figures/*.png`
