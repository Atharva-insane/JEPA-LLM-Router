"""Core data schemas, model metadata registry, and split containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from jepa_router.utils.reproducibility import compute_fingerprint


@dataclass(frozen=True)
class ModelSpec:
    """Metadata, economic pricing, and operational profile for a candidate LLM."""

    model_id: str
    model_version: str = "v1"
    family: str = "generic"
    param_billions: float = 8.0
    context_window: int = 8192
    input_cost_per_1m_usd: float = 0.20
    output_cost_per_1m_usd: float = 0.60
    base_latency_ms: float = 120.0
    ms_per_output_token: float = 8.0
    rate_limit_rpm: int = 1000
    available: bool = True
    is_seen_in_pretrain: bool = True
    tags: tuple[str, ...] = ()

    def compute_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Compute exact inference cost in USD from token counts and pricing."""
        return (
            (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m_usd
            + (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m_usd
        )

    def metadata_vector(self) -> np.ndarray:
        """Return a fixed numeric metadata feature vector available before invocation."""
        return np.array(
            [
                np.log1p(max(0.0, self.param_billions)),
                np.log1p(max(0.0, float(self.context_window))),
                np.log1p(max(0.0, self.input_cost_per_1m_usd)),
                np.log1p(max(0.0, self.output_cost_per_1m_usd)),
                np.log1p(max(0.0, self.base_latency_ms)),
                np.log1p(max(0.0, self.ms_per_output_token)),
                np.log1p(max(0, self.rate_limit_rpm)),
                1.0 if self.available else 0.0,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "family": self.family,
            "param_billions": self.param_billions,
            "context_window": self.context_window,
            "input_cost_per_1m_usd": self.input_cost_per_1m_usd,
            "output_cost_per_1m_usd": self.output_cost_per_1m_usd,
            "base_latency_ms": self.base_latency_ms,
            "ms_per_output_token": self.ms_per_output_token,
            "rate_limit_rpm": self.rate_limit_rpm,
            "available": self.available,
            "is_seen_in_pretrain": self.is_seen_in_pretrain,
            "tags": list(self.tags),
        }


class ModelRegistry:
    """Ordered registry of candidate LLMs and their pricing/metadata profiles."""

    def __init__(self, specs: Iterable[ModelSpec] = ()) -> None:
        self._specs: dict[str, ModelSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.model_id] = spec

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id {model_id!r}")
        return self._specs[model_id]

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    @property
    def model_ids(self) -> list[str]:
        return list(self._specs.keys())

    @property
    def seen_model_ids(self) -> list[str]:
        return [mid for mid, sp in self._specs.items() if sp.is_seen_in_pretrain]

    @property
    def unseen_model_ids(self) -> list[str]:
        return [mid for mid, sp in self._specs.items() if not sp.is_seen_in_pretrain]

    def index_of(self, model_id: str) -> int:
        return self.model_ids.index(model_id)

    def metadata_matrix(self, model_ids: Iterable[str] | None = None) -> np.ndarray:
        ids = list(model_ids) if model_ids is not None else self.model_ids
        return np.stack([self.get(mid).metadata_vector() for mid in ids], axis=0)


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
        return out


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
