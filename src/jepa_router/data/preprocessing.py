"""Leakage-free preprocessing statistics fitted exclusively on permitted training splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_router.data.schemas import RoutingDataset, RoutingRecord

PERMITTED_FIT_SPLITS = frozenset({"pretrain", "train_sup", "train"})


@dataclass
class _ScalerStats:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


class DatasetPreprocessor:
    """Fits embedding and pre-invocation feature scalers solely on permitted training splits."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.fitted_split_name: str | None = None
        self.fitted_fingerprint: str | None = None
        self.q_scaler: _ScalerStats | None = None
        self.r_scaler: _ScalerStats | None = None
        self.meta_scaler: _ScalerStats | None = None

    @staticmethod
    def extract_pre_invocation_features(rec: RoutingRecord) -> np.ndarray:
        """Compute numerical query-level features strictly available before model invocation."""
        return np.array(
            [
                np.log1p(max(0, rec.input_tokens)),
                np.log1p(max(0, len(rec.query_text))),
                float(rec.query_text.count("?") > 0),
                float("```" in rec.query_text or "def " in rec.query_text),
            ],
            dtype=np.float32,
        )

    def fit(self, dataset: RoutingDataset) -> "DatasetPreprocessor":
        """Fit scaling statistics strictly on a permitted training split."""
        if dataset.split_name not in PERMITTED_FIT_SPLITS:
            raise ValueError(
                f"Leakage guard: DatasetPreprocessor.fit() only permits splits in "
                f"{sorted(PERMITTED_FIT_SPLITS)}, got split_name={dataset.split_name!r}."
            )
        if not dataset.records:
            raise ValueError("Cannot fit preprocessor on an empty dataset.")

        meta_feats = np.stack(
            [self.extract_pre_invocation_features(r) for r in dataset.records], axis=0
        )
        self.meta_scaler = _ScalerStats(
            mean=meta_feats.mean(axis=0).astype(np.float32),
            std=(meta_feats.std(axis=0) + self.eps).astype(np.float32),
        )

        if all(r.query_embedding is not None for r in dataset.records):
            q_mat = np.stack([r.query_embedding for r in dataset.records], axis=0).astype(np.float32)
            self.q_scaler = _ScalerStats(
                mean=q_mat.mean(axis=0).astype(np.float32),
                std=(q_mat.std(axis=0) + self.eps).astype(np.float32),
            )
        else:
            self.q_scaler = None

        if all(r.response_embedding is not None for r in dataset.records):
            r_mat = np.stack([r.response_embedding for r in dataset.records], axis=0).astype(np.float32)
            self.r_scaler = _ScalerStats(
                mean=r_mat.mean(axis=0).astype(np.float32),
                std=(r_mat.std(axis=0) + self.eps).astype(np.float32),
            )
        else:
            self.r_scaler = None

        self.fitted_split_name = dataset.split_name
        self.fitted_fingerprint = dataset.fingerprint
        return self

    def transform(self, dataset: RoutingDataset) -> RoutingDataset:
        """Apply fitted train-only scalers to produce a new RoutingDataset copy."""
        if self.fitted_fingerprint is None or self.meta_scaler is None:
            raise RuntimeError("DatasetPreprocessor must be fitted before transform().")

        transformed_records: list[RoutingRecord] = []
        for rec in dataset.records:
            q_emb = (
                self.q_scaler.transform(rec.query_embedding[None])[0]
                if self.q_scaler is not None and rec.query_embedding is not None
                else rec.query_embedding
            )
            r_emb = (
                self.r_scaler.transform(rec.response_embedding[None])[0]
                if self.r_scaler is not None and rec.response_embedding is not None
                else rec.response_embedding
            )
            meta_vec = self.meta_scaler.transform(self.extract_pre_invocation_features(rec)[None])[0]
            new_meta = dict(rec.metadata)
            new_meta["pre_invocation_features"] = meta_vec
            new_meta["preprocessor_train_fingerprint"] = self.fitted_fingerprint
            transformed_records.append(
                RoutingRecord(
                    query_id=rec.query_id,
                    query_text=rec.query_text,
                    response_text=rec.response_text,
                    model_id=rec.model_id,
                    model_version=rec.model_version,
                    quality=rec.quality,
                    quality_provenance=rec.quality_provenance,
                    latency_ms=rec.latency_ms,
                    input_tokens=rec.input_tokens,
                    output_tokens=rec.output_tokens,
                    cost_usd=rec.cost_usd,
                    timestamp=rec.timestamp,
                    task_category=rec.task_category,
                    difficulty=rec.difficulty,
                    split_group=rec.split_group,
                    query_embedding=q_emb,
                    response_embedding=r_emb,
                    metadata=new_meta,
                )
            )
        return RoutingDataset(transformed_records, registry=dataset.registry, split_name=dataset.split_name)

    def fit_transform(self, dataset: RoutingDataset) -> RoutingDataset:
        return self.fit(dataset).transform(dataset)
