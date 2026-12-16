"""Core data schemas, model metadata registry, and split containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from jepa_router.registry.model_registry import ModelRegistry
from jepa_router.registry.model_spec import ModelSpec
from jepa_router.utils.reproducibility import compute_fingerprint


@dataclass
class RoutingRecord:
    """Single query-model execution record preserving provenance, cost, and latency."""

    query_id: str
    query_text: str
    response_text: str
    model_id: str
    model_version: str
    quality: float | None
    quality_provenance: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timestamp: float
    task_category: str = "unknown"
    difficulty: float | None = None
    split_group: str | None = None
    query_embedding: np.ndarray | None = None
    response_embedding: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split_group is None:
            self.split_group = self.query_id
        if self.quality is not None and not (0.0 <= self.quality <= 1.0):
            raise ValueError(f"quality must be in [0, 1], got {self.quality}")
        if self.latency_ms < 0.0 or self.cost_usd < 0.0:
            raise ValueError("latency_ms and cost_usd must be non-negative.")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("Token counts must be non-negative.")

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "quality": self.quality,
            "quality_provenance": self.quality_provenance,
            "latency_ms": float(self.latency_ms),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cost_usd": float(self.cost_usd),
            "timestamp": float(self.timestamp),
            "task_category": self.task_category,
            "difficulty": self.difficulty,
            "split_group": self.split_group,
        }


class RoutingDataset:
    """Container of routing records with fingerprinting and vectorized array views."""

    def __init__(
        self,
        records: list[RoutingRecord],
        registry: ModelRegistry | None = None,
        split_name: str = "unspecified",
    ) -> None:
        self.records = list(records)
        self.registry = registry or ModelRegistry()
        self.split_name = split_name

    def __len__(self) -> int:
        return len(self.records)

    def subset(self, indices: Iterable[int], split_name: str | None = None) -> "RoutingDataset":
        idx_list = list(indices)
        return RoutingDataset(
            [self.records[i] for i in idx_list],
            registry=self.registry,
            split_name=split_name or self.split_name,
        )

    def filter_models(self, model_ids: Iterable[str], split_name: str | None = None) -> "RoutingDataset":
        allowed = set(model_ids)
        return RoutingDataset(
            [r for r in self.records if r.model_id in allowed],
            registry=self.registry,
            split_name=split_name or self.split_name,
        )

    def filter_labelled(self, split_name: str | None = None) -> "RoutingDataset":
        return RoutingDataset(
            [r for r in self.records if r.quality is not None],
            registry=self.registry,
            split_name=split_name or self.split_name,
        )

    def unique_groups(self) -> set[str]:
        return {r.split_group or r.query_id for r in self.records}

    def unique_query_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for r in self.records:
            seen[r.query_id] = None
        return list(seen.keys())

    @property
    def fingerprint(self) -> str:
        payload = {
            "split_name": self.split_name,
            "records": [
                (r.query_id, r.split_group, r.model_id, r.model_version, r.timestamp, r.quality)
                for r in self.records
            ],
        }
        return compute_fingerprint(payload)

    def has_embeddings(self) -> bool:
        return bool(self.records) and all(
            r.query_embedding is not None and r.response_embedding is not None for r in self.records
        )

    def to_long_arrays(self, model_ids: list[str] | None = None) -> dict[str, np.ndarray]:
        """Return aligned long-format arrays across all records."""
        if not self.records:
            raise ValueError("Cannot export arrays from an empty RoutingDataset.")
        mids = model_ids or self.registry.model_ids or sorted({r.model_id for r in self.records})
        mid_to_idx = {m: i for i, m in enumerate(mids)}
        q_embs = (
            np.stack([r.query_embedding for r in self.records], axis=0).astype(np.float32)
            if all(r.query_embedding is not None for r in self.records)
            else None
        )
        r_embs = (
            np.stack([r.response_embedding for r in self.records], axis=0).astype(np.float32)
            if all(r.response_embedding is not None for r in self.records)
            else None
        )
        qualities = np.array(
            [np.nan if r.quality is None else r.quality for r in self.records], dtype=np.float32
        )
        out: dict[str, np.ndarray] = {
            "model_idx": np.array([mid_to_idx[r.model_id] for r in self.records], dtype=np.int64),
            "quality": qualities,
            "has_quality": ~np.isnan(qualities),
            "cost_usd": np.array([r.cost_usd for r in self.records], dtype=np.float32),
            "latency_ms": np.array([r.latency_ms for r in self.records], dtype=np.float32),
            "input_tokens": np.array([r.input_tokens for r in self.records], dtype=np.float32),
            "output_tokens": np.array([r.output_tokens for r in self.records], dtype=np.float32),
            "timestamp": np.array([r.timestamp for r in self.records], dtype=np.float64),
        }
        if q_embs is not None:
            out["query_emb"] = q_embs
        if r_embs is not None:
            out["response_emb"] = r_embs
        return out

    def to_query_matrix(self, model_ids: list[str] | None = None) -> dict[str, np.ndarray]:
        """Pivot paired records into (N_queries, M_models, ...) tensors for routing evaluation."""
        mids = model_ids or self.registry.model_ids or sorted({r.model_id for r in self.records})
        mid_to_idx = {m: i for i, m in enumerate(mids)}
        qids = self.unique_query_ids()
        qid_to_row = {qid: i for i, qid in enumerate(qids)}
        n, m = len(qids), len(mids)

        quality = np.full((n, m), np.nan, dtype=np.float32)
        cost_usd = np.full((n, m), np.nan, dtype=np.float32)
        latency_ms = np.full((n, m), np.nan, dtype=np.float32)
        observed = np.zeros((n, m), dtype=bool)
        query_texts = [""] * n
        tasks = [""] * n
        difficulty = np.full(n, np.nan, dtype=np.float32)

        first_q = next((r.query_embedding for r in self.records if r.query_embedding is not None), None)
        first_r = next((r.response_embedding for r in self.records if r.response_embedding is not None), None)
        q_emb = np.zeros((n, first_q.shape[0]), dtype=np.float32) if first_q is not None else None
        r_emb = np.zeros((n, m, first_r.shape[0]), dtype=np.float32) if first_r is not None else None

        for rec in self.records:
            if rec.model_id not in mid_to_idx:
                continue
            row = qid_to_row[rec.query_id]
            col = mid_to_idx[rec.model_id]
            query_texts[row] = rec.query_text
            tasks[row] = rec.task_category
            if rec.difficulty is not None:
                difficulty[row] = rec.difficulty
            if q_emb is not None and rec.query_embedding is not None:
                q_emb[row] = rec.query_embedding
            if r_emb is not None and rec.response_embedding is not None:
                r_emb[row, col] = rec.response_embedding
            quality[row, col] = np.nan if rec.quality is None else rec.quality
            cost_usd[row, col] = rec.cost_usd
            latency_ms[row, col] = rec.latency_ms
            observed[row, col] = True

        out: dict[str, Any] = {
            "query_ids": np.array(qids),
            "model_ids": np.array(mids),
            "query_texts": np.array(query_texts),
            "tasks": np.array(tasks),
            "difficulty": difficulty,
            "quality": quality,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "observed": observed,
        }
        if q_emb is not None:
            out["query_emb"] = q_emb
        if r_emb is not None:
            out["response_emb"] = r_emb
        q_meta = self.query_meta_matrix(qids)
        if q_meta is not None:
            out["query_meta"] = q_meta
        return out

    def query_meta_matrix(self, qids: Iterable[str] | None = None) -> np.ndarray | None:
        """Return query-aligned pre-invocation feature matrix when present."""
        target_qids = list(qids) if qids is not None else self.unique_query_ids()
        if not self.records or "pre_invocation_features" not in self.records[0].metadata:
            return None
        by_q = {
            r.query_id: r.metadata["pre_invocation_features"]
            for r in self.records
            if "pre_invocation_features" in r.metadata
        }
        if len(by_q) < len(target_qids):
            return None
        return np.stack([by_q[str(q)] for q in target_qids], axis=0).astype(np.float32)


@dataclass
class SplitManifest:
    """Audit manifest certifying disjointness and fingerprints across dataset splits."""

    strategy: str
    fingerprints: dict[str, str]
    record_counts: dict[str, int]
    group_counts: dict[str, int]
    time_ranges: dict[str, tuple[float, float] | None]


@dataclass
class DatasetSplits:
    """Strictly partitioned dataset splits plus optional shifted/unseen-model test sets."""

    pretrain: RoutingDataset
    train_sup: RoutingDataset
    val: RoutingDataset
    cal: RoutingDataset
    test: RoutingDataset
    manifest: SplitManifest
    extra_eval: dict[str, RoutingDataset] = field(default_factory=dict)
