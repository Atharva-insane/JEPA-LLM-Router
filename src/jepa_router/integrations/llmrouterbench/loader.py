"""Schema-faithful loader bridging official LLMRouterBench records into JEPA RoutingDataset."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from jepa_router.data.preprocessing import DatasetPreprocessor
from jepa_router.data.schemas import DatasetSplits, RoutingDataset, RoutingRecord, SplitManifest
from jepa_router.data.splits import assert_no_leakage
from jepa_router.encoders.text import build_text_encoder
from jepa_router.registry import ModelRegistry, ModelSpec

REPO_ROOT = Path(__file__).resolve().parents[4]
THIRD_PARTY_LRB = REPO_ROOT / "third_party" / "LLMRouterBench"


@dataclass
class LLMRouterBenchRecord:
    """Mirror of official baselines.schema.BaselineRecord without third-party import coupling."""

    dataset_id: str
    split: str
    model_name: str
    record_index: int
    origin_query: str
    prompt: str
    prediction: str
    raw_output: Any
    ground_truth: str
    score: float
    prompt_tokens: int
    completion_tokens: int
    cost: float


@dataclass
class LLMRouterBenchDataConfig:
    """Configuration for loading and splitting official LLMRouterBench results."""

    results_dir: str = "benchmarks/llmrouterbench_data/results/bench"
    datasets: list[str] | None = None
    models: list[str] | None = None
    splits: list[str] | None = None
    ood_datasets: list[str] = field(default_factory=list)
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    cal_ratio: float = 0.10
    max_queries_per_dataset: int | None = None
    text_model_name: str = "BAAI/bge-base-en-v1.5"
    text_dim: int = 128
    allow_hashing_fallback: bool = True
    seed: int = 42


def _normalize_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, dict)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _extract_response_text(rec: LLMRouterBenchRecord, max_chars: int = 1200) -> str:
    raw = _normalize_text(rec.raw_output).strip()
    pred = rec.prediction.strip()
    txt = raw if raw else pred
    return txt[:max_chars] if len(txt) > max_chars else txt


def load_llmrouterbench_records(
    results_dir: str | Path,
    *,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    splits: list[str] | None = None,
) -> list[LLMRouterBenchRecord]:
    """Load official LLMRouterBench result JSON files using BaselineDataLoader when present."""
    rdir = Path(results_dir)
    if not rdir.exists():
        raise FileNotFoundError(f"LLMRouterBench results directory not found: {rdir}")

    # Prefer official BaselineDataLoader if third_party/LLMRouterBench and loguru are importable
    used_official = False
    records: list[LLMRouterBenchRecord] = []
    if (THIRD_PARTY_LRB / "baselines" / "data_loader.py").exists():
        try:
            sys_path_added = False
            if str(THIRD_PARTY_LRB) not in sys.path:
                sys.path.insert(0, str(THIRD_PARTY_LRB))
                sys_path_added = True
            from baselines.data_loader import BaselineDataLoader  # type: ignore

            cfg = {
                "results_dir": str(rdir),
                "filters": {
                    "skip_demo": True,
                    "datasets": datasets,
                    "models": models,
                    "splits": splits,
                    "exclude_datasets": None,
                    "exclude_models": None,
                    "exclude_splits": None,
                },
                "columns": {"include": None},
            }
            loader = BaselineDataLoader(config=cfg)
            for rec in loader.load_records_iter():
                records.append(
                    LLMRouterBenchRecord(
                        dataset_id=str(rec.dataset_id),
                        split=str(rec.split),
                        model_name=str(rec.model_name),
                        record_index=int(rec.record_index),
                        origin_query=str(rec.origin_query),
                        prompt=str(rec.prompt),
                        prediction=str(rec.prediction),
                        raw_output=rec.raw_output,
                        ground_truth=str(rec.ground_truth),
                        score=float(rec.score),
                        prompt_tokens=int(rec.prompt_tokens),
                        completion_tokens=int(rec.completion_tokens),
                        cost=float(rec.cost),
                    )
                )
            used_official = True
            if sys_path_added and str(THIRD_PARTY_LRB) in sys.path:
                sys.path.remove(str(THIRD_PARTY_LRB))
        except Exception:
            used_official = False

    if not used_official:
        # Compatible fallback matching official BaselineDataLoader semantics (skip demo, latest file per group)
        grouped: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
        for p in sorted(rdir.rglob("*.json")):
            payload = json.loads(p.read_text(encoding="utf-8"))
            if payload.get("demo", False):
                continue
            ds_name = str(payload.get("dataset_name", ""))
            sp_name = str(payload.get("split", ""))
            m_name = str(payload.get("model_name", ""))
            if datasets is not None and ds_name not in datasets:
                continue
            if models is not None and m_name not in models:
                continue
            if splits is not None and sp_name not in splits:
                continue
            grouped[(ds_name, sp_name, m_name)].append(p)

        for key in sorted(grouped):
            latest = max(grouped[key], key=lambda fp: fp.name)
            payload = json.loads(latest.read_text(encoding="utf-8"))
            ds_name = str(payload["dataset_name"])
            sp_name = str(payload["split"])
            m_name = str(payload["model_name"])
            for item in payload.get("records", []):
                records.append(
                    LLMRouterBenchRecord(
                        dataset_id=ds_name,
                        split=sp_name,
                        model_name=m_name,
                        record_index=int(item["index"]),
                        origin_query=_normalize_text(item.get("origin_query", "")),
                        prompt=_normalize_text(item.get("prompt", "")),
                        prediction=_normalize_text(item.get("prediction", "")),
                        raw_output=item.get("raw_output"),
                        ground_truth=_normalize_text(item.get("ground_truth", "")),
                        score=float(item["score"]) if item.get("score") is not None else 0.0,
                        prompt_tokens=int(item.get("prompt_tokens") or 0),
                        completion_tokens=int(item.get("completion_tokens") or 0),
                        cost=float(item.get("cost") or 0.0),
                    )
                )
    return records


def _infer_model_specs(
    records: list[LLMRouterBenchRecord],
    model_names: list[str],
) -> ModelRegistry:
    """Construct a ModelRegistry with empirical token pricing priors per official LLM."""
    by_m: dict[str, list[LLMRouterBenchRecord]] = defaultdict(list)
    for r in records:
        by_m[r.model_name].append(r)

    specs: list[ModelSpec] = []
    for mid in model_names:
        rows = by_m[mid]
        tot_tok = sum(max(1, r.prompt_tokens + r.completion_tokens) for r in rows)
        tot_cost = sum(max(0.0, r.cost) for r in rows)
        avg_cost_per_tok = (tot_cost / max(1, tot_tok)) if tot_tok > 0 else 1e-6
        # Output tokens are typically priced ~3x input tokens in provider schedules
        in_p_1m = float(max(0.01, avg_cost_per_tok * 600_000.0))
        out_p_1m = float(max(0.01, avg_cost_per_tok * 1_800_000.0))
        lower = mid.lower()
        is_flagship = any(
            k in lower for k in ("gpt-5", "claude", "gemini-2.5-pro", "235b", "deepseek-v3", "deepseek-r1-0528", "glm-4.6", "kimi")
        )
        size_b = 200.0 if is_flagship else 8.0
        base_lat = 2100.0 if is_flagship else 750.0
        ms_tok = 22.0 if is_flagship else 8.0
        tags: list[str] = []
        if any(x in lower for x in ("r1", "thinking", "cogito", "mimo", "openthinker")):
            tags.append("reasoning")
        if "coder" in lower or "fin" in lower:
            tags.append("code")
        specs.append(
            ModelSpec(
                model_id=mid,
                model_version="llmrouterbench-v1",
                provider="llmrouterbench",
                param_billions=size_b,
                input_cost_per_1m_usd=in_p_1m,
                output_cost_per_1m_usd=out_p_1m,
                base_latency_ms=base_lat,
                ms_per_output_token=ms_tok,
                tags=tuple(tags),
            )
        )
    return ModelRegistry(specs)


def records_to_routing_dataset(
    records: list[LLMRouterBenchRecord],
    *,
    text_model_name: str = "BAAI/bge-base-en-v1.5",
    text_dim: int = 128,
    allow_hashing_fallback: bool = True,
    require_complete_models: bool = True,
    max_queries_per_dataset: int | None = None,
    seed: int = 42,
) -> RoutingDataset:
    """Convert flat official BaselineRecords into aligned RoutingDataset + pre/post embeddings."""
    if not records:
        raise ValueError("No LLMRouterBench records provided.")

    by_query: dict[tuple[str, int], dict[str, LLMRouterBenchRecord]] = defaultdict(dict)
    for rec in records:
        key = (rec.dataset_id, rec.record_index)
        by_query[key][rec.model_name] = rec

    all_models = sorted({r.model_name for r in records})
    if require_complete_models:
        valid_keys = [k for k, mdict in by_query.items() if len(mdict) == len(all_models)]
        if not valid_keys:
            # Keep queries observed for at least >= 2 models if partial
            valid_keys = [k for k, mdict in by_query.items() if len(mdict) >= 2]
    else:
        valid_keys = list(by_query.keys())

    # Subsample per dataset deterministically if requested
    by_ds: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for k in sorted(valid_keys):
        by_ds[k[0]].append(k)
    rng = np.random.default_rng(seed)
    selected_keys: list[tuple[str, int]] = []
    for ds_id in sorted(by_ds):
        keys = by_ds[ds_id]
        if max_queries_per_dataset is not None and len(keys) > max_queries_per_dataset:
            chosen = sorted(rng.choice(len(keys), size=max_queries_per_dataset, replace=False).tolist())
            keys = [keys[i] for i in chosen]
        selected_keys.extend(keys)

    if not selected_keys:
        raise ValueError("No aligned multi-model queries available in LLMRouterBench records.")

    # Extract unique query texts cleanly (prefer origin_query for canonical question text, fallback prompt)
    q_texts: list[str] = []
    q_key_order: list[tuple[str, int]] = []
    for key in selected_keys:
        sample_rec = next(iter(by_query[key].values()))
        q_txt = sample_rec.origin_query.strip() or sample_rec.prompt.strip()
        q_texts.append(q_txt)
        q_key_order.append(key)

    try:
        encoder = build_text_encoder(
            model_name=text_model_name,
            dim_if_hashing=text_dim,
            local_files_only=True,
        )
        q_embs = encoder.encode(q_texts)
    except Exception:
        if not allow_hashing_fallback:
            raise
        encoder = build_text_encoder("hashing", dim_if_hashing=text_dim)
        q_embs = encoder.encode(q_texts)

    # Gather response texts cleanly across valid (query, model) pairs
    flat_pairs: list[tuple[tuple[str, int], int, LLMRouterBenchRecord]] = []
    resp_texts: list[str] = []
    for qi, key in enumerate(q_key_order):
        for m_name, rec in sorted(by_query[key].items()):
            flat_pairs.append((key, qi, rec))
            resp_texts.append(_extract_response_text(rec))
    r_embs = encoder.encode(resp_texts)

    # Fit registry priors strictly later or record empirical pricing metadata
    filtered_records = [fp[2] for fp in flat_pairs]
    registry = _infer_model_specs(filtered_records, sorted({r.model_name for r in filtered_records}))

    routing_records: list[RoutingRecord] = []
    for idx, (key, qi, rec) in enumerate(flat_pairs):
        ds_id, rec_idx = key
        qid = f"lrb_{ds_id}_{rec_idx}"
        q_txt = q_texts[qi]
        # Stable prompt group hash prevents duplicate question leakage across splits
        p_hash = hashlib.sha256(q_txt.encode("utf-8")).hexdigest()[:16]
        split_group = f"{ds_id}_{p_hash}"
        mspec = registry.get(rec.model_name)
        lat_ms = float(mspec.base_latency_ms + mspec.ms_per_output_token * min(rec.completion_tokens, 4096))
        routing_records.append(
            RoutingRecord(
                query_id=qid,
                query_text=q_txt,
                response_text=resp_texts[idx],
                model_id=rec.model_name,
                model_version="llmrouterbench-v1",
                quality=float(np.clip(rec.score, 0.0, 1.0)),
                quality_provenance=f"llmrouterbench:{ds_id}",
                latency_ms=lat_ms,
                input_tokens=int(rec.prompt_tokens),
                output_tokens=int(rec.completion_tokens),
                cost_usd=float(rec.cost),
                timestamp=float(rec_idx),
                task_category=ds_id,
                difficulty=float(np.clip(len(q_txt) / 2000.0, 0.05, 0.95)),
                split_group=split_group,
                query_embedding=q_embs[qi],
                response_embedding=r_embs[idx],
                metadata={
                    "dataset_id": ds_id,
                    "original_split": rec.split,
                    "record_index": rec_idx,
                    "prompt_tokens": int(rec.prompt_tokens),
                },
            )
        )

    return RoutingDataset(routing_records, registry=registry, split_name="full")


def split_llmrouterbench_dataset(
    dataset: RoutingDataset,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    cal_ratio: float = 0.10,
    ood_datasets: list[str] | tuple[str, ...] = (),
    seed: int = 42,
) -> tuple[DatasetSplits, DatasetPreprocessor]:
    """Stratified by dataset, grouped by prompt, OOD-capable, train-only preprocessed splits."""
    ood_set = set(ood_datasets)
    by_ds_groups: dict[str, list[str]] = defaultdict(list)
    grp_to_indices: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(dataset.records):
        grp = rec.split_group or rec.query_id
        grp_to_indices[grp].append(idx)
        if grp not in by_ds_groups[rec.task_category]:
            by_ds_groups[rec.task_category].append(grp)

    rng = np.random.default_rng(seed)
    pre_idx: list[int] = []
    sup_idx: list[int] = []
    val_idx: list[int] = []
    cal_idx: list[int] = []
    test_idx: list[int] = []

    pretrain_share = 0.50  # split train_pool between Stage-1 pretrain & Stage-2 (merged when matching full-train baseline budget)
    for ds_id in sorted(by_ds_groups):
        groups = sorted(by_ds_groups[ds_id])
        if ds_id in ood_set:
            for g in groups:
                test_idx.extend(grp_to_indices[g])
            continue
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(4, int(round(train_ratio * n)))
        n_val = max(1, int(round(val_ratio * n)))
        n_cal = max(1, int(round(cal_ratio * n)))
        if n_train + n_val + n_cal >= n:
            n_train = max(2, n - 4)
            n_val = 1
            n_cal = 1
        train_g = groups[:n_train]
        val_g = groups[n_train : n_train + n_val]
        cal_g = groups[n_train + n_val : n_train + n_val + n_cal]
        test_g = groups[n_train + n_val + n_cal :]
        cut_pre = max(1, min(len(train_g) - 1, int(round(pretrain_share * len(train_g)))))
        for g in train_g[:cut_pre]:
            pre_idx.extend(grp_to_indices[g])
        for g in train_g[cut_pre:]:
            sup_idx.extend(grp_to_indices[g])
        for g in val_g:
            val_idx.extend(grp_to_indices[g])
        for g in cal_g:
            cal_idx.extend(grp_to_indices[g])
        for g in test_g:
            test_idx.extend(grp_to_indices[g])

    pre_ds = dataset.subset(pre_idx, split_name="pretrain")
    sup_ds = dataset.subset(sup_idx, split_name="train_sup")
    val_ds = dataset.subset(val_idx, split_name="val")
    cal_ds = dataset.subset(cal_idx, split_name="cal")
    te_ds = dataset.subset(test_idx, split_name="test")

    split_map = {"pretrain": pre_ds, "train_sup": sup_ds, "val": val_ds, "cal": cal_ds, "test": te_ds}
    assert_no_leakage(split_map)

    prep = DatasetPreprocessor().fit(pre_ds)
    splits_p = DatasetSplits(
        pretrain=prep.transform(pre_ds),
        train_sup=prep.transform(sup_ds),
        val=prep.transform(val_ds),
        cal=prep.transform(cal_ds),
        test=prep.transform(te_ds),
        manifest=SplitManifest(
            strategy="llmrouterbench_stratified_prompt_group",
            fingerprints={k: v.fingerprint for k, v in split_map.items()},
            record_counts={k: len(v) for k, v in split_map.items()},
            group_counts={k: len(v.unique_groups()) for k, v in split_map.items()},
            time_ranges={k: None for k in split_map},
        ),
    )
    return splits_p, prep


def estimate_preinvocation_costs_from_train(
    train_ds: RoutingDataset,
    eval_ds: RoutingDataset,
    model_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Predict per-(query, model) cost & latency strictly without post-invocation test info."""
    tr_mat = train_ds.to_query_matrix(model_ids)
    # Linear regression of cost on input_tokens or per-model mean cost scaled by prompt length ratio
    tr_prompts = np.array([max(8, len(t.split())) for t in tr_mat["query_texts"]], dtype=np.float64)
    mean_tr_len = max(float(tr_prompts.mean()), 1.0)
    mean_cost_by_m = np.nanmean(tr_mat["cost_usd"], axis=0)
    mean_lat_by_m = np.nanmean(tr_mat["latency_ms"], axis=0)

    ev_mat = eval_ds.to_query_matrix(model_ids)
    ev_prompts = np.array([max(8, len(t.split())) for t in ev_mat["query_texts"]], dtype=np.float64)
    # Moderate 0.35 sensitivity to prompt length + 0.65 fixed per-model generation cost prior
    scale = (0.65 + 0.35 * (ev_prompts / mean_tr_len))[:, None]
    cost_hat = (scale * mean_cost_by_m[None, :]).astype(np.float32)
    lat_hat = np.broadcast_to(mean_lat_by_m[None, :], (len(ev_prompts), len(model_ids))).astype(np.float32).copy()
    return cost_hat, lat_hat
