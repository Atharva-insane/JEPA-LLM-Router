"""Ingestion and serialization for real query-response routing datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from jepa_router.data.schemas import ModelRegistry, ModelSpec, RoutingDataset, RoutingRecord


def _approx_token_count(text: str) -> int:
    return max(1, int(np.ceil(len(text) / 4.0)))


def _parse_optional_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str) and val.strip().lower() in {"", "none", "null", "nan"}:
        return None
    return float(val)


def _parse_embedding(val: Any) -> np.ndarray | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str):
        val = json.loads(val)
    return np.asarray(val, dtype=np.float32)


def load_long_records(
    records_or_rows: Sequence[Mapping[str, Any]],
    *,
    registry: ModelRegistry | None = None,
    split_name: str = "unspecified",
    default_quality_provenance: str = "external_dataset",
) -> RoutingDataset:
    """Ingest long-format query-response logs with optional quality labels."""
    reg = registry or ModelRegistry()
    parsed: list[RoutingRecord] = []

    for idx, row in enumerate(records_or_rows):
        model_id = str(row["model_id"])
        model_version = str(row.get("model_version", "v1"))
        if model_id not in reg:
            reg.register(ModelSpec(model_id=model_id, model_version=model_version))
        spec = reg.get(model_id)

        query_text = str(row["query"]) if "query" in row else str(row["query_text"])
        response_text = str(row.get("response", row.get("response_text", "")))
        query_id = str(row.get("query_id", f"q_{idx:06d}"))

        in_tokens = int(row.get("input_tokens") or _approx_token_count(query_text))
        out_tokens = int(row.get("output_tokens") or _approx_token_count(response_text))

        raw_cost = _parse_optional_float(row.get("cost_usd"))
        cost_usd = raw_cost if raw_cost is not None else spec.compute_cost_usd(in_tokens, out_tokens)

        raw_lat = _parse_optional_float(row.get("latency_ms"))
        latency_ms = raw_lat if raw_lat is not None else spec.base_latency_ms + spec.ms_per_output_token * out_tokens

        quality = _parse_optional_float(row.get("quality"))
        provenance = str(row.get("quality_provenance", default_quality_provenance if quality is not None else "none"))
        if quality is None:
            provenance = "none"

        timestamp = float(row.get("timestamp", float(idx)))
        difficulty = _parse_optional_float(row.get("difficulty"))

        parsed.append(
            RoutingRecord(
                query_id=query_id,
                query_text=query_text,
                response_text=response_text,
                model_id=model_id,
                model_version=model_version,
                quality=quality,
                quality_provenance=provenance,
                latency_ms=latency_ms,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                cost_usd=cost_usd,
                timestamp=timestamp,
                task_category=str(row.get("task_category", "unknown")),
                difficulty=difficulty,
                split_group=str(row.get("split_group", query_id)),
                query_embedding=_parse_embedding(row.get("query_embedding")),
                response_embedding=_parse_embedding(row.get("response_embedding")),
                metadata=dict(row.get("metadata", {})) if isinstance(row.get("metadata"), dict) else {},
            )
        )
    return RoutingDataset(parsed, registry=reg, split_name=split_name)


def load_wide_routerbench(
    df: pd.DataFrame,
    model_ids: Sequence[str],
    *,
    registry: ModelRegistry | None = None,
    split_name: str = "unspecified",
    query_col: str = "prompt",
    query_id_col: str = "sample_id",
    task_col: str = "eval_name",
    response_suffix: str = "|model_response",
    quality_suffix: str = "",
    cost_suffix: str = "|total_cost",
    latency_suffix: str = "|latency_ms",
    quality_provenance: str = "routerbench_eval",
) -> RoutingDataset:
    """Ingest wide RouterBench-style DataFrame (one row per query, columns per model)."""
    long_rows: list[dict[str, Any]] = []
    for row_idx, row in df.iterrows():
        qid = str(row[query_id_col]) if query_id_col in df.columns else f"rb_{row_idx:06d}"
        q_text = str(row[query_col])
        task = str(row[task_col]) if task_col in df.columns else "unknown"
        ts = float(row["timestamp"]) if "timestamp" in df.columns else float(row_idx)
        for mid in model_ids:
            q_col = f"{mid}{quality_suffix}"
            r_col = f"{mid}{response_suffix}"
            c_col = f"{mid}{cost_suffix}"
            l_col = f"{mid}{latency_suffix}"
            long_rows.append(
                {
                    "query_id": qid,
                    "query_text": q_text,
                    "response_text": "" if r_col not in df.columns or pd.isna(row[r_col]) else str(row[r_col]),
                    "model_id": mid,
                    "model_version": "v1",
                    "quality": None if q_col not in df.columns else row[q_col],
                    "quality_provenance": quality_provenance,
                    "cost_usd": None if c_col not in df.columns else row[c_col],
                    "latency_ms": None if l_col not in df.columns else row[l_col],
                    "timestamp": ts,
                    "task_category": task,
                    "split_group": qid,
                }
            )
    return load_long_records(
        long_rows,
        registry=registry,
        split_name=split_name,
        default_quality_provenance=quality_provenance,
    )


def load_dataset_file(
    path: str | Path,
    *,
    registry: ModelRegistry | None = None,
    split_name: str = "unspecified",
    wide_model_ids: Sequence[str] | None = None,
) -> RoutingDataset:
    """Load a RoutingDataset from JSONL, CSV, or Parquet."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if wide_model_ids is not None:
            return load_wide_routerbench(pd.DataFrame(rows), wide_model_ids, registry=registry, split_name=split_name)
        return load_long_records(rows, registry=registry, split_name=split_name)
    if suffix == ".csv":
        df = pd.read_csv(p)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
    else:
        raise ValueError(f"Unsupported dataset format {suffix!r} for {p}")

    if wide_model_ids is not None:
        return load_wide_routerbench(df, wide_model_ids, registry=registry, split_name=split_name)
    return load_long_records(df.to_dict(orient="records"), registry=registry, split_name=split_name)


def save_dataset_jsonl(dataset: RoutingDataset, path: str | Path, *, include_embeddings: bool = True) -> Path:
    """Save a RoutingDataset in canonical JSONL format preserving all provenance fields."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in dataset.records:
            row = {
                "query_id": rec.query_id,
                "query_text": rec.query_text,
                "response_text": rec.response_text,
                "model_id": rec.model_id,
                "model_version": rec.model_version,
                "quality": rec.quality,
                "quality_provenance": rec.quality_provenance,
                "latency_ms": rec.latency_ms,
                "input_tokens": rec.input_tokens,
                "output_tokens": rec.output_tokens,
                "cost_usd": rec.cost_usd,
                "timestamp": rec.timestamp,
                "task_category": rec.task_category,
                "difficulty": rec.difficulty,
                "split_group": rec.split_group,
                "metadata": {
                    k: v
                    for k, v in rec.metadata.items()
                    if not isinstance(v, np.ndarray)
                },
            }
            if include_embeddings and rec.query_embedding is not None:
                row["query_embedding"] = rec.query_embedding.tolist()
            if include_embeddings and rec.response_embedding is not None:
                row["response_embedding"] = rec.response_embedding.tolist()
            fh.write(json.dumps(row) + "\n")
    return out
