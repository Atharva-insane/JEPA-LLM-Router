"""CLI entrypoint to evaluate JEPA-LLM-Router on official LLMRouterBench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.integrations.llmrouterbench.runner import run_llmrouterbench_experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run JEPA vs LLMRouterBench baselines benchmark.")
    parser.add_argument("--config", type=str, default="benchmarks/configs/llmrouterbench.yaml")
    parser.add_argument("--fast", action="store_true", help="Fast 1-seed subset for CI verification.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    res = run_llmrouterbench_experiment(cfg, fast=args.fast)
    j = res["aggregated"]["JEPA-SIGReg"]["avg_acc"]
    bs = res["aggregated"]["LRB-BestSingle"]["avg_acc"]
    av = res["aggregated"]["Avengers"]["avg_acc"]
    print(
        f"Completed LLMRouterBench ({res['n_unique_queries']} queries x {res['n_models']} models, "
        f"{len(res['seeds'])} seeds) in {res['wall_time_sec']:.1f}s | "
        f"JEPA-SIGReg AvgAcc={j['mean']:.4f} vs BestSingle={bs['mean']:.4f}, Avengers={av['mean']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
