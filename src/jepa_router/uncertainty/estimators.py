"""Decomposed predictive (aleatoric), epistemic, and OOD uncertainty estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.covariance import LedoitWolf

from jepa_router.models.heads import RouterPredictionBatch

PERMITTED_FIT_SPLITS = frozenset({"pretrain", "train_sup", "train"})


def _deterministic_kmeans(x: np.ndarray, k: int, n_iter: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight deterministic k-means without subprocess CPU-count probes."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=k, replace=False)
    centers = x[idx].copy()
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(n_iter):
        dists = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                centers[c] = x[mask].mean(axis=0)
    return centers, labels


class MahalanobisOODDetector:
    """Cluster-conditional regularized Mahalanobis distance OOD detector."""

    def __init__(
        self,
        shrinkage: float = 1e-2,
        use_ledoit_wolf: bool = True,
        n_clusters: int = 6,
    ) -> None:
        self.shrinkage = shrinkage
        self.use_ledoit_wolf = use_ledoit_wolf
        self.n_clusters = n_clusters
        self.centers_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.train_median_: float = 0.0
        self.train_iqr_: float = 1.0

    def fit(self, sx_train: np.ndarray, *, split_name: str = "train") -> "MahalanobisOODDetector":
        if split_name not in PERMITTED_FIT_SPLITS:
            raise ValueError(
                f"Leakage guard: OOD detector must fit on {sorted(PERMITTED_FIT_SPLITS)}, got {split_name!r}."
            )
        x = np.asarray(sx_train, dtype=np.float64)
        k_eff = min(self.n_clusters, max(1, x.shape[0] // 8))
        if k_eff > 1:
            centers, labels = _deterministic_kmeans(x, k_eff)
            self.centers_ = centers
            residuals = x - self.centers_[labels]
        else:
            self.centers_ = x.mean(axis=0, keepdims=True)
            residuals = x - self.centers_

        if self.use_ledoit_wolf and x.shape[0] > 5:
            lw = LedoitWolf(assume_centered=True).fit(residuals)
            cov = lw.covariance_ + self.shrinkage * np.eye(x.shape[1])
        else:
            cov = (residuals.T @ residuals) / max(1, x.shape[0] - 1) + self.shrinkage * np.eye(x.shape[1])
        self.precision_ = np.linalg.pinv(cov)
        raw_tr = self.raw_distance(x)
        self.train_median_ = float(np.median(raw_tr))
        q75, q25 = np.percentile(raw_tr, [75, 25])
        self.train_iqr_ = float(max(q75 - q25, 1e-4))
        return self

    def raw_distance(self, sx: np.ndarray) -> np.ndarray:
        if self.centers_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisOODDetector must be fitted first.")
        x = np.asarray(sx, dtype=np.float64)
        # Minimum Mahalanobis distance to any learned training cluster center
        diffs = x[:, None, :] - self.centers_[None, :, :]  # (N, C, D)
        sq = np.einsum("ncd,dd,ncd->nc", diffs, self.precision_, diffs)
        return np.sqrt(np.maximum(sq.min(axis=1), 0.0)).astype(np.float32)

    def score(self, sx: np.ndarray) -> np.ndarray:
        """Return positive-clipped robust z-score relative to training Mahalanobis distances."""
        raw = self.raw_distance(sx)
        return np.maximum(0.0, (raw - self.train_median_) / self.train_iqr_).astype(np.float32)


class CosineKNNOODDetector:
    """Cosine k-nearest-neighbor distance OOD detector."""

    def __init__(self, k: int = 10, max_ref: int = 2048) -> None:
        self.k = k
        self.max_ref = max_ref
        self.ref_normed_: np.ndarray | None = None
        self.train_median_: float = 0.0
        self.train_iqr_: float = 1.0

    @staticmethod
    def _l2_norm(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norms, 1e-8)

    def fit(self, sx_train: np.ndarray, *, split_name: str = "train") -> "CosineKNNOODDetector":
        if split_name not in PERMITTED_FIT_SPLITS:
            raise ValueError(
                f"Leakage guard: OOD detector must fit on {sorted(PERMITTED_FIT_SPLITS)}, got {split_name!r}."
            )
        x = np.asarray(sx_train, dtype=np.float32)
        if len(x) > self.max_ref:
            idx = np.linspace(0, len(x) - 1, self.max_ref, dtype=int)
            x = x[idx]
        self.ref_normed_ = self._l2_norm(x)
        raw_tr = self.raw_distance(x, exclude_self=True)
        self.train_median_ = float(np.median(raw_tr))
        q75, q25 = np.percentile(raw_tr, [75, 25])
        self.train_iqr_ = float(max(q75 - q25, 1e-4))
        return self

    def raw_distance(self, sx: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        if self.ref_normed_ is None:
            raise RuntimeError("CosineKNNOODDetector must be fitted first.")
        q = self._l2_norm(np.asarray(sx, dtype=np.float32))
        sims = q @ self.ref_normed_.T
        k_eff = min(self.k + (1 if exclude_self else 0), sims.shape[1])
        top_sims = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        if exclude_self and k_eff > 1:
            top_sims = np.sort(top_sims, axis=1)[:, :-1]
        return (1.0 - top_sims.mean(axis=1)).astype(np.float32)

    def score(self, sx: np.ndarray) -> np.ndarray:
        raw = self.raw_distance(sx)
        return np.maximum(0.0, (raw - self.train_median_) / self.train_iqr_).astype(np.float32)


@dataclass
class UncertaintyBundle:
    """Explicitly decomposed uncertainty signals per query and candidate model."""

    aleatoric: np.ndarray     # (N, M) predictive / data variability std
    epistemic: np.ndarray     # (N, M) ensemble disagreement std
    ood_query: np.ndarray     # (N,) query-level distribution shift score
    ood: np.ndarray           # (N, M) broadcast OOD score
    total_std: np.ndarray     # (N, M) combined predictive + epistemic std
    quality_lcb: np.ndarray | None = None
    quality_ucb: np.ndarray | None = None
    failure_prob: np.ndarray | None = None


class UncertaintyDecomposer:
    """Computes aleatoric, epistemic, and OOD uncertainty from router predictions."""

    def __init__(
        self,
        *,
        ood_method: Literal["mahalanobis", "knn_cosine", "hybrid"] = "hybrid",
        ood_shrinkage: float = 1e-2,
        latent_var_weight: float = 0.05,
        n_clusters: int = 6,
    ) -> None:
        self.ood_method = ood_method
        self.latent_var_weight = latent_var_weight
        self.maha = MahalanobisOODDetector(shrinkage=ood_shrinkage, n_clusters=n_clusters)
        self.knn = CosineKNNOODDetector(k=10)
        self.input_knn = CosineKNNOODDetector(k=10)
        self.has_input_ood = False
        self.is_fitted = False

    def fit_ood(
        self,
        sx_train: np.ndarray,
        *,
        query_emb_train: np.ndarray | None = None,
        split_name: str = "train_sup",
    ) -> "UncertaintyDecomposer":
        self.maha.fit(sx_train, split_name=split_name)
        self.knn.fit(sx_train, split_name=split_name)
        if query_emb_train is not None:
            self.input_knn.fit(query_emb_train, split_name=split_name)
            self.has_input_ood = True
        else:
            self.has_input_ood = False
        self.is_fitted = True
        return self

    def decompose(
        self,
        pred: RouterPredictionBatch,
        *,
        query_emb: np.ndarray | None = None,
    ) -> UncertaintyBundle:
        """Separate predictive (aleatoric), epistemic, and OOD uncertainty."""
        if not self.is_fitted:
            raise RuntimeError("UncertaintyDecomposer.fit_ood() must be called on training latents first.")

        alea_var = np.maximum(0.0, pred.quality_alea_var) + self.latent_var_weight * np.maximum(
            0.0, pred.latent_alea_var
        )
        epi_var = np.maximum(0.0, pred.quality_epi_var) + self.latent_var_weight * np.maximum(
            0.0, pred.latent_epi_var
        )

        aleatoric = np.sqrt(alea_var).astype(np.float32)
        epistemic = np.sqrt(epi_var).astype(np.float32)

        if self.ood_method == "mahalanobis":
            ood_q = self.maha.score(pred.sx)
        elif self.ood_method == "knn_cosine":
            ood_q = self.knn.score(pred.sx)
        elif self.ood_method == "hybrid":
            ood_q = 0.5 * self.maha.score(pred.sx) + 0.5 * self.knn.score(pred.sx)
            if self.has_input_ood and query_emb is not None:
                ood_q = 0.5 * ood_q + 0.5 * self.input_knn.score(query_emb)
            ood_q = ood_q.astype(np.float32)
        else:
            raise ValueError(f"Unknown ood_method {self.ood_method!r}.")

        ood_mat = np.repeat(ood_q[:, None], pred.quality_mean.shape[1], axis=1).astype(np.float32)
        total_std = np.sqrt(alea_var + epi_var).astype(np.float32)
        return UncertaintyBundle(
            aleatoric=aleatoric,
            epistemic=epistemic,
            ood_query=ood_q,
            ood=ood_mat,
            total_std=total_std,
        )
