"""CLI and programmatic runner for declarative experiment YAML/JSON configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.experiment import ExperimentConfig  # noqa: E402
from experiments.pipeline import ExperimentPipeline  # noqa: E402
from experiments.results import ExperimentReport  # noqa: E402


def run_experiment_from_config(config_path: str | Path) -> ExperimentReport:
    """Load an ExperimentConfig YAML/JSON file and execute the full pipeline."""
    path = Path(config_path)
    cfg = (
        ExperimentConfig.from_json(path)
        if path.suffix.lower() == ".json"
        else ExperimentConfig.from_yaml(path)
    )
    return ExperimentPipeline(cfg).run()


def run_all_configs(config_dir: str | Path) -> list[ExperimentReport]:
    """Execute all YAML/JSON experiment specs inside a directory in sorted order."""
    directory = Path(config_dir)
    paths = sorted(
        list(directory.glob("*.yaml"))
        + list(directory.glob("*.yml"))
        + list(directory.glob("*.json"))
    )
    return [run_experiment_from_config(p) for p in paths]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a JEPA-LLM-Router experiment config.")
    parser.add_argument("--config", type=str, help="Path to YAML/JSON experiment config.")
    parser.add_argument("--config-dir", type=str, help="Directory of YAML/JSON configs to run.")
    args = parser.parse_args(argv)

    if args.config:
        rep = run_experiment_from_config(args.config)
        print(f"Completed {rep.experiment_name} ({len(rep.results)} runs) -> {rep.config_hash[:12]}")
        return 0
    if args.config_dir:
        reps = run_all_configs(args.config_dir)
        print(f"Completed {len(reps)} experiments from {args.config_dir}.")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
