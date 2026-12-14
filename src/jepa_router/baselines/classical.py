"""Classical, heuristic, and frozen-embedding baseline routers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor

from jepa_router.data.schemas import ModelRegistry, RoutingDataset


class BaseRouterBaseline(ABC):
    """Unified interface for all baseline routers predicting (N, M) quality scores."""

    name: str = "base"

    @abstractmethod
    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "BaseRouterBaseline":
        """Fit the router strictly on permitted training data."""

    @abstractmethod
    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return predicted quality scores in [0, 1] of shape (N, M)."""


def _combine_features(query_emb: np.ndarray, query_meta: np.ndarray | None) -> np.ndarray:
    if query_meta is None:
        return np.asarray(query_emb, dtype=np.float32)
    return np.concatenate([query_emb, query_meta], axis=-1).astype(np.float32)


def _matrix_meta(dataset: RoutingDataset, qids: np.ndarray) -> np.ndarray | None:
    if not dataset.records or "pre_invocation_features" not in dataset.records[0].metadata:
        return None
    by_q = {
        r.query_id: r.metadata["pre_invocation_features"]
        for r in dataset.records
        if "pre_invocation_features" in r.metadata
    }
    if len(by_q) != len(qids):
        return None
    return np.stack([by_q[str(q)] for q in qids], axis=0).astype(np.float32)


class RandomRouter(BaseRouterBaseline):
    """Uniform random model preference baseline."""

    name = "Random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_models = 0

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "RandomRouter":
        del dataset
        self.n_models = len(model_ids)
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts, query_meta
        return self.rng.uniform(0.0, 1.0, size=(len(query_emb), self.n_models)).astype(np.float32)


class CheapestRouter(BaseRouterBaseline):
    """Always prefers the cheapest available model by registry token pricing."""

    name = "Cheapest"

    def __init__(self) -> None:
        self.scores_: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "CheapestRouter":
        reg: ModelRegistry = dataset.registry
        costs = np.array(
            [reg.get(m).input_cost_per_1m_usd + reg.get(m).output_cost_per_1m_usd for m in model_ids],
            dtype=np.float32,
        )
        # Higher score for cheaper models
        inv = 1.0 - (costs - costs.min()) / max(float(costs.max() - costs.min()), 1e-6)
        self.scores_ = np.clip(0.5 + 0.4 * inv, 0.0, 1.0).astype(np.float32)
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts, query_meta
        assert self.scores_ is not None
        return np.repeat(self.scores_[None, :], len(query_emb), axis=0)


class StrongestRouter(BaseRouterBaseline):
    """Always prefers the model with highest empirical training quality (or largest scale)."""

    name = "Strongest"

    def __init__(self) -> None:
        self.scores_: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "StrongestRouter":
        mat = dataset.filter_labelled().to_query_matrix(model_ids)
        self.scores_ = np.nanmean(mat["quality"], axis=0).astype(np.float32)
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts, query_meta
        assert self.scores_ is not None
        return np.repeat(self.scores_[None, :], len(query_emb), axis=0)


class RuleBasedRouter(BaseRouterBaseline):
    """Heuristic pre-invocation router using query text complexity and keyword signals."""

    name = "Rule-Based"

    def __init__(self) -> None:
        self.model_ids_: list[str] = []
        self.mean_scores_: np.ndarray | None = None
        self.costs_: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "RuleBasedRouter":
        self.model_ids_ = list(model_ids)
        mat = dataset.filter_labelled().to_query_matrix(model_ids)
        self.mean_scores_ = np.nanmean(mat["quality"], axis=0).astype(np.float32)
        self.costs_ = np.array(
            [dataset.registry.get(m).output_cost_per_1m_usd for m in model_ids], dtype=np.float32
        )
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_meta
        assert self.mean_scores_ is not None and self.costs_ is not None
        n_q = len(query_emb)
        scores = np.repeat(self.mean_scores_[None, :], n_q, axis=0)
        if query_texts is None:
            return scores
        cheapest_idx = int(np.argmin(self.costs_))
        strongest_idx = int(np.argmax(self.mean_scores_))
        code_models = [i for i, m in enumerate(self.model_ids_) if "code" in m or "stem" in m]
        for i, txt in enumerate(query_texts):
            low = txt.lower()
            is_hard = any(k in low for k in ("advanced", "proof", "theorem", "eigenvalue", "causal"))
            is_code = any(k in low for k in ("code", "async", "sql", "buffer", "ast", "def "))
            is_easy = "introductory" in low or len(txt) < 65
            if is_code and code_models:
                scores[i, code_models[0]] += 0.18
            elif is_hard:
                scores[i, strongest_idx] += 0.18
            elif is_easy:
                scores[i, cheapest_idx] += 0.12
        return np.clip(scores, 0.0, 1.0).astype(np.float32)


class KNNRouter(BaseRouterBaseline):
    """Non-parametric k-Nearest-Neighbors quality regressor on query embeddings."""

    name = "kNN"

    def __init__(self, k: int = 15) -> None:
        self.k = k
        self.model: KNeighborsRegressor | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "KNNRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        y = np.nan_to_num(mat["quality"], nan=0.5)
        self.model = KNeighborsRegressor(n_neighbors=min(self.k, len(feats))).fit(feats, y)
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        assert self.model is not None
        feats = _combine_features(query_emb, query_meta)
        return np.clip(self.model.predict(feats), 0.0, 1.0).astype(np.float32)


class LogisticRegressionRouter(BaseRouterBaseline):
    """Per-model Logistic Regression estimating P(quality >= threshold | query)."""

    name = "Logistic Regression"

    def __init__(self, adequacy_threshold: float = 0.70, c_reg: float = 1.0) -> None:
        self.adequacy_threshold = adequacy_threshold
        self.c_reg = c_reg
        self.clfs_: list[LogisticRegression | float] = []

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "LogisticRegressionRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        self.clfs_ = []
        for col in range(len(model_ids)):
            y_col = mat["quality"][:, col]
            valid = ~np.isnan(y_col)
            y_bin = (y_col[valid] >= self.adequacy_threshold).astype(int)
            if len(np.unique(y_bin)) < 2:
                self.clfs_.append(float(y_col[valid].mean()))
            else:
                self.clfs_.append(LogisticRegression(C=self.c_reg, max_iter=1000).fit(feats[valid], y_bin))
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        feats = _combine_features(query_emb, query_meta)
        cols = []
        for clf in self.clfs_:
            if isinstance(clf, float):
                cols.append(np.full(len(feats), clf, dtype=np.float32))
            else:
                cols.append(clf.predict_proba(feats)[:, 1].astype(np.float32))
        return np.stack(cols, axis=1)


class XGBoostRouter(BaseRouterBaseline):
    """Gradient boosted trees per model (uses xgboost if available, else HistGradientBoosting)."""

    name = "XGBoost"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.models_: list[object] = []
        self.backend: str = "unknown"

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "XGBoostRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        self.models_ = []

        try:
            import xgboost as xgb  # type: ignore

            use_xgb = True
            self.backend = "xgboost"
        except Exception:
            use_xgb = False
            self.backend = "sklearn_hgbt"

        for col in range(len(model_ids)):
            y_col = mat["quality"][:, col]
            valid = ~np.isnan(y_col)
            if use_xgb:
                reg = xgb.XGBRegressor(
                    n_estimators=120,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    random_state=self.seed,
                    n_jobs=1,
                )
            else:
                reg = HistGradientBoostingRegressor(
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.06,
                    random_state=self.seed,
                )
            reg.fit(feats[valid], y_col[valid])
            self.models_.append(reg)
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        feats = _combine_features(query_emb, query_meta)
        cols = [np.clip(m.predict(feats), 0.0, 1.0).astype(np.float32) for m in self.models_]  # type: ignore[attr-defined]
        return np.stack(cols, axis=1)


class FrozenEmbeddingRegressionRouter(BaseRouterBaseline):
    """Frozen pretrained query embedding + RidgeCV linear quality regression per model."""

    name = "Frozen Emb + Ridge"

    def __init__(self, alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 200.0)) -> None:
        self.alphas = alphas
        self.regs_: list[RidgeCV] = []

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "FrozenEmbeddingRegressionRouter":
        labelled = dataset.filter_labelled()
        mat = labelled.to_query_matrix(model_ids)
        feats = _combine_features(mat["query_emb"], _matrix_meta(labelled, mat["query_ids"]))
        self.regs_ = []
        for col in range(len(model_ids)):
            y_col = mat["quality"][:, col]
            valid = ~np.isnan(y_col)
            self.regs_.append(RidgeCV(alphas=self.alphas).fit(feats[valid], y_col[valid]))
        return self

    def predict_quality(
        self,
        query_emb: np.ndarray,
        *,
        query_texts: Sequence[str] | None = None,
        query_meta: np.ndarray | None = None,
    ) -> np.ndarray:
        del query_texts
        feats = _combine_features(query_emb, query_meta)
        cols = [np.clip(r.predict(feats), 0.0, 1.0).astype(np.float32) for r in self.regs_]
        return np.stack(cols, axis=1)
