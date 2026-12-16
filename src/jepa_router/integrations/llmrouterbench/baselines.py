"""Official LLMRouterBench baseline adaptations adapted to offline embeddings."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from jepa_router.baselines.classical import BaseRouterBaseline
from jepa_router.data.schemas import RoutingDataset


class LLMRouterBenchRandom(BaseRouterBaseline):
    """Official Random baseline: uniform random model scores per query."""

    name = "LRB-Random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.n_models = 0

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "LLMRouterBenchRandom":
        self.n_models = len(model_ids)
        return self

    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.uniform(0.0, 1.0, size=(len(query_emb), self.n_models)).astype(np.float32)


class LLMRouterBenchBestSingle(BaseRouterBaseline):
    """Official Best-Single baseline: selects best average-accuracy model on training data."""

    name = "LRB-BestSingle"

    def __init__(self) -> None:
        self.model_means: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "LLMRouterBenchBestSingle":
        mat = dataset.to_query_matrix(model_ids)
        self.model_means = np.nanmean(mat["quality"], axis=0).astype(np.float32)
        return self

    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        assert self.model_means is not None
        return np.broadcast_to(self.model_means[None, :], (len(query_emb), len(self.model_means))).astype(np.float32).copy()


class AvengersRouter(BaseRouterBaseline):
    """Avengers (SimpleClusterRouter): K-means normalized query clusters -> cluster model accuracy."""

    name = "Avengers"

    def __init__(self, n_clusters: int = 16, seed: int = 0) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.kmeans: KMeans | None = None
        self.cluster_acc_: np.ndarray | None = None
        self.global_acc_: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "AvengersRouter":
        mat = dataset.to_query_matrix(model_ids)
        x = normalize(mat["query_emb"].astype(np.float64), norm="l2")
        y = mat["quality"]
        k = max(2, min(self.n_clusters, len(x) // 4))
        self.kmeans = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit(x)
        self.global_acc_ = np.nanmean(y, axis=0).astype(np.float32)
        c_acc = np.zeros((k, len(model_ids)), dtype=np.float32)
        labels = self.kmeans.labels_
        for ci in range(k):
            mask = labels == ci
            c_acc[ci] = np.nanmean(y[mask], axis=0) if mask.any() else self.global_acc_
        self.cluster_acc_ = np.nan_to_num(c_acc, nan=0.0).astype(np.float32)
        return self

    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        assert self.kmeans is not None and self.cluster_acc_ is not None
        x = normalize(np.asarray(query_emb, dtype=np.float64), norm="l2")
        c_ids = self.kmeans.predict(x)
        return self.cluster_acc_[c_ids]


class AvengersProRouter(BaseRouterBaseline):
    """Avengers-Pro (BalanceClusterRouter): cluster-level normalized accuracy and cost trade-off."""

    name = "Avengers-Pro"

    def __init__(self, n_clusters: int = 16, seed: int = 0) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.kmeans: KMeans | None = None
        self.cluster_acc_: np.ndarray | None = None
        self.cluster_cost_: np.ndarray | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "AvengersProRouter":
        mat = dataset.to_query_matrix(model_ids)
        x = normalize(mat["query_emb"].astype(np.float64), norm="l2")
        y = mat["quality"]
        c = mat["cost_usd"]
        k = max(2, min(self.n_clusters, len(x) // 4))
        self.kmeans = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit(x)
        g_acc = np.nanmean(y, axis=0)
        g_cost = np.nanmean(c, axis=0)
        c_acc = np.zeros((k, len(model_ids)), dtype=np.float32)
        c_cost = np.zeros((k, len(model_ids)), dtype=np.float32)
        for ci in range(k):
            mask = self.kmeans.labels_ == ci
            c_acc[ci] = np.nanmean(y[mask], axis=0) if mask.any() else g_acc
            c_cost[ci] = np.nanmean(c[mask], axis=0) if mask.any() else g_cost
        self.cluster_acc_ = np.nan_to_num(c_acc, nan=0.0).astype(np.float32)
        self.cluster_cost_ = np.nan_to_num(c_cost, nan=float(np.nanmean(c))).astype(np.float32)
        return self

    def predict_quality_and_cluster_cost(self, query_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.kmeans is not None and self.cluster_acc_ is not None and self.cluster_cost_ is not None
        x = normalize(np.asarray(query_emb, dtype=np.float64), norm="l2")
        c_ids = self.kmeans.predict(x)
        return self.cluster_acc_[c_ids], self.cluster_cost_[c_ids]

    def predict_balance_scores(self, query_emb: np.ndarray, *, perf_weight: float = 0.7) -> np.ndarray:
        """Exact BalanceClusterRouter per-cluster min-max normalized score."""
        acc, cost = self.predict_quality_and_cluster_cost(query_emb)
        a_min = acc.min(axis=1, keepdims=True)
        a_rng = np.maximum(acc.max(axis=1, keepdims=True) - a_min, 1e-6)
        norm_acc = (acc - a_min) / a_rng
        c_max = np.maximum(cost.max(axis=1, keepdims=True), 1e-8)
        cost_score = 1.0 - (cost / c_max)
        return (perf_weight * norm_acc + (1.0 - perf_weight) * cost_score).astype(np.float32)

    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        acc, _ = self.predict_quality_and_cluster_cost(query_emb)
        return acc


class _TextMFNet(nn.Module):
    def __init__(self, n_models: int, q_dim: int, emb_dim: int = 64, noise_alpha: float = 0.05) -> None:
        super().__init__()
        self.P = nn.Embedding(n_models, emb_dim)
        self.text_proj = nn.Linear(q_dim, emb_dim, bias=False)
        self.head = nn.Linear(emb_dim, 1)
        self.noise_alpha = noise_alpha

    def forward(self, q_emb: torch.Tensor, m_idx: torch.Tensor, *, add_noise: bool = False) -> torch.Tensor:
        if add_noise:
            q_emb = q_emb + torch.randn_like(q_emb) * self.noise_alpha
        p = F.normalize(self.P(m_idx), p=2, dim=-1)
        q = F.normalize(self.text_proj(q_emb), p=2, dim=-1)
        return self.head(p * q).squeeze(-1)


class EmbedLLMMFRouter(BaseRouterBaseline):
    """EmbedLLM / RouteLLM Matrix Factorization bilinear router (`TextMF` / `MFModel`)."""

    name = "EmbedLLM-MF"

    def __init__(self, emb_dim: int = 64, steps: int = 240, lr: float = 3e-3, seed: int = 0) -> None:
        self.emb_dim = emb_dim
        self.steps = steps
        self.lr = lr
        self.seed = seed
        self.net: _TextMFNet | None = None
        self.n_models = 0

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "EmbedLLMMFRouter":
        torch.manual_seed(self.seed)
        arr = dataset.filter_labelled().to_long_arrays(model_ids)
        self.n_models = len(model_ids)
        q_t = torch.from_numpy(arr["query_emb"]).float()
        m_t = torch.from_numpy(arr["model_idx"]).long()
        y_t = torch.from_numpy(arr["quality"]).float()

        self.net = _TextMFNet(self.n_models, q_t.shape[1], emb_dim=self.emb_dim)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        rng = np.random.default_rng(self.seed)
        bs = min(256, len(q_t))
        self.net.train()
        for _ in range(self.steps):
            idx = rng.integers(0, len(q_t), size=bs)
            opt.zero_grad(set_to_none=True)
            logits = self.net(q_t[idx], m_t[idx], add_noise=True)
            loss = F.binary_cross_entropy_with_logits(logits, y_t[idx])
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        q_t = torch.from_numpy(np.asarray(query_emb, dtype=np.float32))
        n_q = len(q_t)
        cols = []
        for m in range(self.n_models):
            m_t = torch.full((n_q,), m, dtype=torch.long)
            cols.append(torch.sigmoid(self.net(q_t, m_t, add_noise=False)).numpy())
        return np.stack(cols, axis=1).astype(np.float32)


class RouterDCRouter(BaseRouterBaseline):
    """RouterDC Dual-Contrastive cosine alignment router."""

    name = "RouterDC"

    def __init__(self, emb_dim: int = 64, steps: int = 240, temperature: float = 0.2, seed: int = 0) -> None:
        self.emb_dim = emb_dim
        self.steps = steps
        self.temperature = temperature
        self.seed = seed
        self.q_proj: nn.Module | None = None
        self.m_emb: nn.Embedding | None = None
        self.n_models = 0

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "RouterDCRouter":
        torch.manual_seed(self.seed)
        mat = dataset.to_query_matrix(model_ids)
        q_t = torch.from_numpy(mat["query_emb"]).float()
        y_t = torch.from_numpy(np.nan_to_num(mat["quality"], nan=0.0)).float()
        self.n_models = len(model_ids)

        self.q_proj = nn.Sequential(
            nn.Linear(q_t.shape[1], 128),
            nn.GELU(),
            nn.Linear(128, self.emb_dim),
        )
        self.m_emb = nn.Embedding(self.n_models, self.emb_dim)
        nn.init.normal_(self.m_emb.weight, std=0.2)

        opt = torch.optim.AdamW(list(self.q_proj.parameters()) + list(self.m_emb.parameters()), lr=2e-3, weight_decay=1e-4)
        rng = np.random.default_rng(self.seed)
        bs = min(128, len(q_t))
        for _ in range(self.steps):
            idx = rng.integers(0, len(q_t), size=bs)
            qb = q_t[idx]
            yb = y_t[idx]
            hq = F.normalize(self.q_proj(qb), p=2, dim=-1)
            hm = F.normalize(self.m_emb.weight, p=2, dim=-1)
            logits = (hq @ hm.T) / self.temperature
            # Soft target distribution over passing models + BCE calibration anchor
            pos_mask = (yb > 0.5).float()
            row_sum = pos_mask.sum(dim=1, keepdim=True)
            valid = (row_sum.squeeze(-1) > 0)
            loss_dc = torch.tensor(0.0)
            if valid.any():
                soft_tgt = pos_mask[valid] / row_sum[valid]
                log_p = F.log_softmax(logits[valid], dim=-1)
                loss_dc = -(soft_tgt * log_p).sum(dim=-1).mean()
            loss_bce = F.binary_cross_entropy_with_logits(logits * self.temperature * 3.0, yb)
            loss = 0.5 * loss_dc + 0.5 * loss_bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        assert self.q_proj is not None and self.m_emb is not None
        self.q_proj.eval()
        q_t = torch.from_numpy(np.asarray(query_emb, dtype=np.float32))
        hq = F.normalize(self.q_proj(q_t), p=2, dim=-1)
        hm = F.normalize(self.m_emb.weight, p=2, dim=-1)
        # Scale calibrated cosine alignment into [0, 1] probability space
        return torch.sigmoid((hq @ hm.T) * 3.0).numpy().astype(np.float32)


class GraphRouterBaseline(BaseRouterBaseline):
    """Bipartite Query-Model Edge Predictor adapted from GraphRouter."""

    name = "GraphRouter"

    def __init__(self, hidden_dim: int = 96, steps: int = 240, seed: int = 0) -> None:
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.seed = seed
        self.q_enc: nn.Module | None = None
        self.m_enc: nn.Module | None = None
        self.edge_head: nn.Module | None = None
        self.m_feats_: torch.Tensor | None = None

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "GraphRouterBaseline":
        torch.manual_seed(self.seed)
        arr = dataset.filter_labelled().to_long_arrays(model_ids)
        q_t = torch.from_numpy(arr["query_emb"]).float()
        m_t = torch.from_numpy(arr["model_idx"]).long()
        y_t = torch.from_numpy(arr["quality"]).float()
        if dataset.registry is not None:
            m_mat = dataset.registry.metadata_matrix(model_ids)
        else:
            m_mat = np.eye(len(model_ids), dtype=np.float32)
        self.m_feats_ = torch.from_numpy(m_mat).float()

        self.q_enc = nn.Sequential(nn.Linear(q_t.shape[1], self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU())
        self.m_enc = nn.Sequential(nn.Linear(self.m_feats_.shape[1], self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU())
        self.edge_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        params = list(self.q_enc.parameters()) + list(self.m_enc.parameters()) + list(self.edge_head.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
        rng = np.random.default_rng(self.seed)
        bs = min(256, len(q_t))
        for _ in range(self.steps):
            idx = rng.integers(0, len(q_t), size=bs)
            hq = self.q_enc(q_t[idx])
            hm = self.m_enc(self.m_feats_[m_t[idx]])
            logits = self.edge_head(torch.cat([hq, hm], dim=-1)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return self

    @torch.no_grad()
    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        assert self.q_enc is not None and self.m_enc is not None and self.edge_head is not None and self.m_feats_ is not None
        self.q_enc.eval()
        self.m_enc.eval()
        self.edge_head.eval()
        hq = self.q_enc(torch.from_numpy(np.asarray(query_emb, dtype=np.float32)))  # (N, H)
        hm = self.m_enc(self.m_feats_)  # (M, H)
        n_q, n_m = hq.shape[0], hm.shape[0]
        hq_exp = hq[:, None, :].expand(n_q, n_m, -1)
        hm_exp = hm[None, :, :].expand(n_q, n_m, -1)
        logits = self.edge_head(torch.cat([hq_exp, hm_exp], dim=-1)).squeeze(-1)
        return torch.sigmoid(logits).numpy().astype(np.float32)


class FrugalGPTCascadeRouter(BaseRouterBaseline):
    """Per-model calibrated logistic scorer ordered by FrugalGPT cascade quality-cost utility."""

    name = "FrugalGPT"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.scorers: list[LogisticRegression | float] = []

    def fit(self, dataset: RoutingDataset, model_ids: list[str]) -> "FrugalGPTCascadeRouter":
        mat = dataset.to_query_matrix(model_ids)
        x = mat["query_emb"]
        self.scorers = []
        for col in range(len(model_ids)):
            y_col = mat["quality"][:, col]
            valid = ~np.isnan(y_col)
            y_bin = (y_col[valid] > 0.5).astype(np.int64)
            if len(np.unique(y_bin)) < 2:
                self.scorers.append(float(y_col[valid].mean()) if valid.any() else 0.0)
            else:
                clf = LogisticRegression(C=0.5, max_iter=300, random_state=self.seed).fit(x[valid], y_bin)
                self.scorers.append(clf)
        return self

    def predict_quality(self, query_emb: np.ndarray, **kwargs) -> np.ndarray:
        x = np.asarray(query_emb, dtype=np.float32)
        cols = []
        for sc in self.scorers:
            if isinstance(sc, float):
                cols.append(np.full(len(x), sc, dtype=np.float32))
            else:
                cols.append(sc.predict_proba(x)[:, 1].astype(np.float32))
        return np.stack(cols, axis=1).astype(np.float32)
