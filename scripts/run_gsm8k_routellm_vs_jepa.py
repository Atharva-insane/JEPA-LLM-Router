"""Run JEPA vs RouteLLM on RouterBench 5-shot GSM8K and output AIQ table + Pareto plot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_router.integrations.routerbench_gsm8k import run_gsm8k_experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JEPA vs RouteLLM on RouterBench 5-shot GSM8K.")
    parser.add_argument("--pkl", type=str, default="benchmarks/routerbench_data/routerbench_5shot.pkl")
    parser.add_argument("--cache", type=str, default="benchmarks/routerbench_data/cache/gsm8k_5shot_bge_small.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--embed-backend", type=str, default="bge_small", choices=["bge_small", "hashing"])
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args(argv)

    res = run_gsm8k_experiment(
        pkl_path=args.pkl,
        cache_path=args.cache,
        seeds=args.seeds,
        embed_backend=args.embed_backend,
        max_queries=args.max_queries,
    )
    for pk, pdata in res["pairs"].items():
        agg = pdata["aggregated_aiq"]
        print(
            f"[{pk}] RouteLLM AIQ={agg['RouteLLM']['mean']:.4f} | "
            f"JEPA(Δŷ) AIQ={agg['JEPA (Δŷ)']['mean']:.4f} | "
            f"JEPA(Δŷ/Δĉ) AIQ={agg['JEPA (Δŷ/Δĉ)']['mean']:.4f} | "
            f"Random={agg['Random']['mean']:.4f} | Oracle={agg['Oracle']['mean']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
