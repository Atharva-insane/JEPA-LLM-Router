"""Data schemas, synthetic world generators, real dataset ingestion, and leakage-free splits."""

from jepa_router.data.ingestion import (
    load_dataset_file,
    load_long_records,
    load_wide_routerbench,
    save_dataset_jsonl,
)
from jepa_router.data.preprocessing import DatasetPreprocessor
from jepa_router.data.schemas import (
    DatasetSplits,
    ModelRegistry,
    ModelSpec,
    RoutingDataset,
    RoutingRecord,
    SplitManifest,
)
from jepa_router.data.splits import assert_no_leakage, create_splits
from jepa_router.data.synthetic import (
    RESPONSE_MODES,
    TASKS,
    WORLD_SPECS,
    SyntheticWorldGenerator,
    WorldSpec,
)

__all__ = [
    "DatasetPreprocessor",
    "DatasetSplits",
    "ModelRegistry",
    "ModelSpec",
    "RESPONSE_MODES",
    "RoutingDataset",
    "RoutingRecord",
    "SplitManifest",
    "SyntheticWorldGenerator",
    "TASKS",
    "WORLD_SPECS",
    "WorldSpec",
    "assert_no_leakage",
    "create_splits",
    "load_dataset_file",
    "load_long_records",
    "load_wide_routerbench",
    "save_dataset_jsonl",
]
