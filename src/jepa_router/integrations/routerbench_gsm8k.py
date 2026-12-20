"""RouterBench GSM8K loader, honest tokenizer cost recomputation, AIQ metric, and JEPA vs RouteLLM runner."""

from __future__ import annotations

import ast
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_router.config import ProjectConfig
from jepa_router.data.preprocessing import DatasetPreprocessor
from jepa_router.data.schemas import DatasetSplits, RoutingDataset, RoutingRecord, SplitManifest
from jepa_router.data.splits import assert_no_leakage
from jepa_router.encoders.text import HashingTextEncoder
from jepa_router.evaluation import bootstrap_ci, matrix_meta_for_dataset
from jepa_router.registry import ModelRegistry, ModelSpec
from jepa_router.training import TrainingOrchestrator
from jepa_router.utils import get_git_revision, seed_everything

SLM_MODEL = "mistralai/mistral-7b-chat"
LLM_GPT4 = "gpt-4-1106-preview"
LLM_GPT35 = "gpt-3.5-turbo-1106"
GSM8K_MODELS = [SLM_MODEL, LLM_GPT4, LLM_GPT35]

# List prices from RouterBench paper / screenshots ($ per 1M tokens)
GSM8K_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    SLM_MODEL: (0.20, 0.20),
    LLM_GPT4: (10.0, 30.0),
    LLM_GPT35: (1.0, 2.0),
}


def unwrap_prompt(val: Any) -> tuple[str, str]:
    """Return (full_5shot_prompt, target_question_only) from RouterBench list-encoded string."""
    raw = str(val)
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list) and len(parsed) >= 1:
                full = "\n".join(str(x) for x in parsed)
                target = str(parsed[-1]).strip()
                return full, target
        except Exception:
            pass
    return raw, raw.strip()


def unwrap_response(val: Any) -> str:
    """Extract clean response text from RouterBench list-encoded or plain string."""
    raw = str(val)
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list) and len(parsed) >= 1:
                return "\n".join(str(x) for x in parsed).strip()
        except Exception:
            pass
    return raw.strip()


def build_gsm8k_registry() -> ModelRegistry:
    specs = [
        ModelSpec(
            model_id=SLM_MODEL,
            model_version="v0.1",
            family="mistral",
            param_billions=7.0,
            context_window=8192,
            input_cost_per_1m_usd=0.20,
            output_cost_per_1m_usd=0.20,
            base_latency_ms=180.0,
            ms_per_output_token=8.0,
            provider="together",
            tags=("slm", "math"),
        ),
        ModelSpec(
            model_id=LLM_GPT4,
            model_version="1106-preview",
            family="gpt-4",
            param_billions=200.0,
            context_window=128000,
            input_cost_per_1m_usd=10.0,
            output_cost_per_1m_usd=30.0,
            base_latency_ms=650.0,
            ms_per_output_token=22.0,
            provider="openai",
            tags=("llm", "frontier"),
        ),
        ModelSpec(
            model_id=LLM_GPT35,
            model_version="1106",
            family="gpt-3.5",
            param_billions=20.0,
            context_window=16385,
            input_cost_per_1m_usd=1.0,
            output_cost_per_1m_usd=2.0,
            base_latency_ms=280.0,
            ms_per_output_token=10.0,
            provider="openai",
            tags=("llm", "mid"),
        ),
    ]
    return ModelRegistry(specs)


def _encode_bge_texts(
    texts: list[str],
    *,
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 64,
    max_length: int = 320,
    local_files_only: bool = True,
) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    mdl = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inp = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            emb = mdl(**inp).last_hidden_state[:, 0]
            emb = F.normalize(emb, p=2, dim=-1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
            if (start // batch_size) % 25 == 0 and len(texts) > 500:
                print(f"  encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(chunks, axis=0)


def prepare_gsm8k_cache(
    pkl_path: str | Path = "benchmarks/routerbench_data/routerbench_5shot.pkl",
    cache_path: str | Path = "benchmarks/routerbench_data/cache/gsm8k_5shot_bge_small.npz",
    *,
    embed_backend: str = "bge_small",
    hashing_dim: int = 64,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Load RouterBench GSM8K, recompute exact per-tokenizer USD costs, and cache BGE embeddings."""
    cpath = Path(cache_path)
    if cpath.exists() and not force_rebuild:
        data = np.load(cpath, allow_pickle=True)
        return {k: data[k] for k in data.files}

    df = pd.read_pickle(pkl_path)
    gsm = df[df["eval_name"].astype(str).str.startswith("grade-school-math")].reset_index(drop=True)
    n = len(gsm)

    full_prompts: list[str] = []
    target_questions: list[str] = []
    for val in gsm["prompt"].tolist():
        fp, tq = unwrap_prompt(val)
        full_prompts.append(fp)
        target_questions.append(tq)

    responses: dict[str, list[str]] = {
        m: [unwrap_response(v) for v in gsm[f"{m}|model_response"].tolist()] for m in GSM8K_MODELS
    }

    # Exact tokenizers: cl100k_base for GPT-4 / GPT-3.5; SentencePiece v1 for Mistral-7B
    import tiktoken
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    enc_gpt = tiktoken.get_encoding("cl100k_base")
    tok_mis = MistralTokenizer.v1().instruct_tokenizer.tokenizer

    in_tokens = np.zeros((n, 3), dtype=np.int32)
    out_tokens = np.zeros((n, 3), dtype=np.int32)
    honest_cost_usd = np.zeros((n, 3), dtype=np.float64)
    raw_cost_usd = np.zeros((n, 3), dtype=np.float64)
    scores = np.zeros((n, 3), dtype=np.float32)

    print(f"Tokenizing {n} GSM8K problems & responses (Mistral v1 + cl100k_base)...", flush=True)
    for i in range(n):
        fp = full_prompts[i]
        toks_mis_in = len(tok_mis.encode(fp, bos=True, eos=False))
        toks_gpt_in = len(enc_gpt.encode(fp))

        toks_mis_out = len(tok_mis.encode(responses[SLM_MODEL][i], bos=False, eos=False))
        toks_g4_out = len(enc_gpt.encode(responses[LLM_GPT4][i]))
        toks_g3_out = len(enc_gpt.encode(responses[LLM_GPT35][i]))

        in_tokens[i] = [toks_mis_in, toks_gpt_in, toks_gpt_in]
        out_tokens[i] = [toks_mis_out, toks_g4_out, toks_g3_out]

        honest_cost_usd[i, 0] = (toks_mis_in * 0.20 + toks_mis_out * 0.20) / 1_000_000.0
        honest_cost_usd[i, 1] = (toks_gpt_in * 10.0 + toks_g4_out * 30.0) / 1_000_000.0
        honest_cost_usd[i, 2] = (toks_gpt_in * 1.0 + toks_g3_out * 2.0) / 1_000_000.0

    for j, m in enumerate(GSM8K_MODELS):
        scores[:, j] = gsm[m].to_numpy(dtype=np.float32)
        raw_cost_usd[:, j] = gsm[f"{m}|total_cost"].to_numpy(dtype=np.float64)

    if embed_backend == "hashing":
        henc = HashingTextEncoder(dim=hashing_dim)
        q_emb = henc.encode(target_questions)
        r_mis = henc.encode(responses[SLM_MODEL])
        r_g4 = henc.encode(responses[LLM_GPT4])
        r_g3 = henc.encode(responses[LLM_GPT35])
    else:
        print(f"Encoding {n} questions with BAAI/bge-small-en-v1.5...", flush=True)
        q_emb = _encode_bge_texts(target_questions, max_length=256)
        print(f"Encoding {n} Mistral-7B responses...", flush=True)
        r_mis = _encode_bge_texts(responses[SLM_MODEL], max_length=320)
        print(f"Encoding {n} GPT-4 responses...", flush=True)
        r_g4 = _encode_bge_texts(responses[LLM_GPT4], max_length=320)
        print(f"Encoding {n} GPT-3.5 responses...", flush=True)
        r_g3 = _encode_bge_texts(responses[LLM_GPT35], max_length=320)

    sample_ids = gsm["sample_id"].astype(str).to_numpy()
    prompt_lens = np.array([len(p) for p in target_questions], dtype=np.int32)
    q_texts_arr = np.array(target_questions)

    payload = {
        "sample_ids": sample_ids,
        "q_texts": q_texts_arr,
        "q_emb": q_emb,
        "r_emb_mistral": r_mis,
        "r_emb_gpt4": r_g4,
        "r_emb_gpt35": r_g3,
        "scores": scores,
        "honest_cost_usd": honest_cost_usd,
        "raw_cost_usd": raw_cost_usd,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "prompt_chars": prompt_lens,
    }
    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cpath, **payload)
    print(f"Cached GSM8K dataset to {cpath}", flush=True)
    return payload


def build_pair_splits_from_cache(
    cache: dict[str, Any],
    *,
    llm_model: str,
    seed: int = 0,
    train_frac: float = 0.80,
    pretrain_within_train: float = 0.55,
    max_queries: int | None = None,
) -> tuple[DatasetSplits, DatasetPreprocessor, dict[str, Any]]:
    """Build strict zero-leakage DatasetSplits for binary pair (Mistral-7B vs Target LLM)."""
    assert llm_model in {LLM_GPT4, LLM_GPT35}
    col_slm = 0
    col_llm = 1 if llm_model == LLM_GPT4 else 2
    r_llm_key = "r_emb_gpt4" if llm_model == LLM_GPT4 else "r_emb_gpt35"

    n_total = len(cache["q_emb"])
    idx_all = np.arange(n_total)
    if max_queries is not None and max_queries < n_total:
        rng_sub = np.random.default_rng(seed + 100)
        idx_all = np.sort(rng_sub.choice(n_total, size=max_queries, replace=False))

    rng = np.random.default_rng(seed)
    perm = idx_all.copy()
    rng.shuffle(perm)
    n_train = int(round(train_frac * len(perm)))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    n_pre = int(round(pretrain_within_train * len(train_idx)))
    pre_idx = train_idx[:n_pre]
    # Keep a tiny cal slice strictly from train side; train_sup has rest of train
    cal_cut = max(20, int(0.10 * len(train_idx)))
    sup_idx = train_idx[n_pre:-cal_cut]
    cal_idx = train_idx[-cal_cut:]
    val_idx = cal_idx  # binary threshold sweep uses predicted scores + quantile sweeps directly without leakage

    reg = build_gsm8k_registry()
    reg_pair = ModelRegistry([reg.get(SLM_MODEL), reg.get(llm_model)])

    def _make_ds(indices: np.ndarray, split_name: str) -> RoutingDataset:
        recs: list[RoutingRecord] = []
        for qi in indices:
            qid = str(cache["sample_ids"][qi])
            qt = str(cache["q_texts"][qi])
            qe = cache["q_emb"][qi].astype(np.float32)
            for m_id, col, r_arr in (
                (SLM_MODEL, col_slm, cache["r_emb_mistral"]),
                (llm_model, col_llm, cache[r_llm_key]),
            ):
                in_tok = int(cache["in_tokens"][qi, col])
                out_tok = int(cache["out_tokens"][qi, col])
                ms = reg_pair.get(m_id)
                recs.append(
                    RoutingRecord(
                        query_id=qid,
                        query_text=qt,
                        response_text="",
                        model_id=m_id,
                        model_version=ms.model_version,
                        quality=float(cache["scores"][qi, col]),
                        quality_provenance="routerbench_5shot_gsm8k",
                        latency_ms=ms.estimate_latency_ms(out_tok),
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=float(cache["honest_cost_usd"][qi, col]),
                        timestamp=float(qi),
                        task_category="grade-school-math",
                        difficulty=None,
                        split_group=qid,
                        query_embedding=qe,
                        response_embedding=r_arr[qi].astype(np.float32),
                    )
                )
        return RoutingDataset(recs, registry=reg_pair, split_name=split_name)

    pre_ds = _make_ds(pre_idx, "pretrain")
    sup_ds = _make_ds(sup_idx, "train_sup")
    val_ds = _make_ds(val_idx, "val")
    cal_ds = _make_ds(cal_idx, "cal")
    te_ds = _make_ds(test_idx, "test")
    assert_no_leakage({"pretrain": pre_ds, "train_sup": sup_ds, "cal": cal_ds, "test": te_ds})

    prep = DatasetPreprocessor().fit(pre_ds)
    splits_p = DatasetSplits(
        pretrain=prep.transform(pre_ds),
        train_sup=prep.transform(sup_ds),
        val=prep.transform(val_ds),
        cal=prep.transform(cal_ds),
        test=prep.transform(te_ds),
        manifest=SplitManifest(
            strategy="gsm8k_5shot_random",
            fingerprints={"pretrain": pre_ds.fingerprint, "train_sup": sup_ds.fingerprint, "test": te_ds.fingerprint},
            record_counts={"pretrain": len(pre_ds), "train_sup": len(sup_ds), "test": len(te_ds)},
            group_counts={"pretrain": len(pre_idx), "train_sup": len(sup_idx), "test": len(test_idx)},
            time_ranges={},
        ),
    )
    pair_stats = {
        "n_train_queries": int(len(train_idx)),
        "n_test_queries": int(len(test_idx)),
        "mistral_acc_test": float(cache["scores"][test_idx, col_slm].mean()),
        "llm_acc_test": float(cache["scores"][test_idx, col_llm].mean()),
        "mistral_cost_test": float(cache["honest_cost_usd"][test_idx, col_slm].mean()),
        "llm_cost_test": float(cache["honest_cost_usd"][test_idx, col_llm].mean()),
    }
    return splits_p, prep, pair_stats


class RouteLLMMFRouter:
    """Official RouteLLM Matrix Factorization router matching `third_party/LLMRouterBench/.../train_matrix_factorization.py`."""

    def __init__(self, dim: int = 128, epochs: int = 60, batch_size: int = 64, lr: float = 3e-4, alpha: float = 0.08, seed: int = 0) -> None:
        self.dim = dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.alpha = alpha
        self.seed = seed
        self.P: nn.Embedding | None = None
        self.text_proj: nn.Linear | None = None
        self.classifier: nn.Linear | None = None

    def fit(self, train_ds: RoutingDataset, slm_id: str, llm_id: str) -> "RouteLLMMFRouter":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        mat = train_ds.to_query_matrix([slm_id, llm_id])
        q_emb = mat["query_emb"].astype(np.float32)
        y = mat["quality"]  # (N, 2) -> col 0 SLM, col 1 LLM

        # Build pairwise winner/loser samples per official PairwiseDataset (ties skipped as no strict winner)
        win_idx: list[int] = []
        lose_idx: list[int] = []
        q_idx: list[int] = []
        for i in range(len(y)):
            if y[i, 1] > y[i, 0] + 1e-6:
                win_idx.append(1)
                lose_idx.append(0)
                q_idx.append(i)
            elif y[i, 0] > y[i, 1] + 1e-6:
                win_idx.append(0)
                lose_idx.append(1)
                q_idx.append(i)

        q_t = torch.from_numpy(q_emb[q_idx])
        w_t = torch.tensor(win_idx, dtype=torch.long)
        l_t = torch.tensor(lose_idx, dtype=torch.long)

        text_dim = q_emb.shape[1]
        self.P = nn.Embedding(2, self.dim)
        self.text_proj = nn.Linear(text_dim, self.dim, bias=False)
        self.classifier = nn.Linear(self.dim, 1, bias=False)

        params = list(self.P.parameters()) + list(self.text_proj.parameters()) + list(self.classifier.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-5)

        rng = np.random.default_rng(self.seed)
        n_pairs = len(q_t)
        steps_per_epoch = max(1, (n_pairs + self.batch_size - 1) // self.batch_size)
        for _ in range(self.epochs):
            perm = rng.permutation(n_pairs)
            for s in range(steps_per_epoch):
                b = perm[s * self.batch_size : (s + 1) * self.batch_size]
                if len(b) == 0:
                    continue
                pw = F.normalize(self.P(w_t[b]), p=2, dim=-1)
                pl = F.normalize(self.P(l_t[b]), p=2, dim=-1)
                qb = q_t[b] + torch.randn_like(q_t[b]) * self.alpha
                pq = self.text_proj(qb)
                logits = self.classifier((pw - pl) * pq).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict_strong_win_rate(self, query_emb: np.ndarray) -> np.ndarray:
        """Exact `MatrixFactorizationRouter.calculate_strong_win_rate`: sigmoid(score(LLM - SLM | q))."""
        assert self.P is not None and self.text_proj is not None and self.classifier is not None
        self.P.eval()
        self.text_proj.eval()
        self.classifier.eval()
        q_t = torch.from_numpy(np.asarray(query_emb, dtype=np.float32))
        p_llm = F.normalize(self.P(torch.tensor([1])), p=2, dim=-1)
        p_slm = F.normalize(self.P(torch.tensor([0])), p=2, dim=-1)
        pq = self.text_proj(q_t)
        logits = self.classifier((p_llm - p_slm) * pq).squeeze(-1)
        return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


def compute_pareto_and_aiq(
    routing_scores: np.ndarray,
    acc_slm: np.ndarray,
    acc_llm: np.ndarray,
    cost_slm: np.ndarray,
    cost_llm: np.ndarray,
    *,
    n_grid: int = 51,
) -> dict[str, Any]:
    """Sweep thresholds over `routing_scores` (route to LLM iff score >= t), return Pareto curve & AIQ."""
    # Combine uniform thresholds [0, 0.1, ..., 1.0] + fine score quantiles so ALL thresholds are covered
    uni = np.linspace(0.0, 1.0, 11)
    q_pts = np.quantile(routing_scores, np.linspace(0.0, 1.0, n_grid))
    thresholds = np.unique(np.concatenate([uni, q_pts, [routing_scores.min() - 1e-6, routing_scores.max() + 1e-6]]))

    raw_pts: list[tuple[float, float]] = []
    for t in thresholds:
        use_llm = routing_scores >= t
        acc = float(np.where(use_llm, acc_llm, acc_slm).mean())
        cost = float(np.where(use_llm, cost_llm, cost_slm).mean())
        raw_pts.append((cost, acc))

    # Anchor exact endpoints (0% LLM and 100% LLM)
    c_slm_m, a_slm_m = float(cost_slm.mean()), float(acc_slm.mean())
    c_llm_m, a_llm_m = float(cost_llm.mean()), float(acc_llm.mean())
    raw_pts.append((c_slm_m, a_slm_m))
    raw_pts.append((c_llm_m, a_llm_m))

    pts = np.asarray(raw_pts, dtype=np.float64)
    # Build upper Pareto hull (non-dominated monotonic curve) across [c_slm_m, c_llm_m]
    pts = pts[(pts[:, 0] >= c_slm_m - 1e-12) & (pts[:, 0] <= c_llm_m + 1e-12)]
    order = np.argsort(pts[:, 0])
    pts_sorted = pts[order]

    # Upper monotonic frontier (at any cost c, take best achievable accuracy at cost <= c)
    pareto_c: list[float] = []
    pareto_a: list[float] = []
    best_a = -1.0
    for c, a in pts_sorted:
        if a > best_a + 1e-12 or len(pareto_c) == 0:
            best_a = max(best_a, float(a))
            pareto_c.append(float(c))
            pareto_a.append(best_a)
    # Ensure exact endpoint at c_llm_m
    if pareto_c[-1] < c_llm_m - 1e-12:
        pareto_c.append(c_llm_m)
        pareto_a.append(max(best_a, a_llm_m))

    pc = np.asarray(pareto_c, dtype=np.float64)
    pa = np.asarray(pareto_a, dtype=np.float64)
    span = max(c_llm_m - c_slm_m, 1e-12)
    norm_c = (pc - c_slm_m) / span

    # Step-function / conservative integral OR upper-envelope trapezoidal AUC
    # Using exact trapezoidal rule over the normalized Pareto frontier [0, 1]
    aiq = float(np.trapezoid(pa, x=norm_c))
    random_aiq = float(0.5 * (a_slm_m + a_llm_m))

    # Theoretical Oracle AIQ: greedy sort by continuous delta_acc / delta_cost
    gain = acc_llm - acc_slm
    dc = np.maximum(cost_llm - cost_slm, 1e-9)
    oracle_score = gain / dc
    o_order = np.argsort(-oracle_score)
    oc = [c_slm_m]
    oa = [a_slm_m]
    cur_c = cost_slm.copy()
    cur_a = acc_slm.copy()
    # Evaluate dense cumulative fractions along exact oracle order
    for k in np.unique(np.linspace(1, len(o_order), 80, dtype=int)):
        sel = o_order[:k]
        tmp_c = cur_c.copy()
        tmp_a = cur_a.copy()
        tmp_c[sel] = cost_llm[sel]
        tmp_a[sel] = acc_llm[sel]
        oc.append(float(tmp_c.mean()))
        oa.append(float(tmp_a.mean()))
    oc.append(c_llm_m)
    oa.append(a_llm_m)
    o_arr = np.column_stack([oc, oa])
    o_arr = o_arr[np.argsort(o_arr[:, 0])]
    # Upper hull of oracle
    o_best = -1.0
    o_pc, o_pa = [], []
    for c, a in o_arr:
        if a > o_best + 1e-12 or not o_pc:
            o_best = max(o_best, float(a))
            o_pc.append(float(c))
            o_pa.append(o_best)
    if o_pc[-1] < c_llm_m - 1e-12:
        o_pc.append(c_llm_m)
        o_pa.append(o_best)
    oracle_aiq = float(np.trapezoid(np.asarray(o_pa), x=(np.asarray(o_pc) - c_slm_m) / span))

    return {
        "aiq": aiq,
        "random_aiq": random_aiq,
        "aiq_gain_over_random": float(aiq - random_aiq),
        "oracle_aiq": oracle_aiq,
        "pareto_cost": pc.tolist(),
        "pareto_acc": pa.tolist(),
        "raw_cost": pts_sorted[:, 0].tolist(),
        "raw_acc": pts_sorted[:, 1].tolist(),
    }


def run_gsm8k_experiment(
    *,
    pkl_path: str | Path = "benchmarks/routerbench_data/routerbench_5shot.pkl",
    cache_path: str | Path = "benchmarks/routerbench_data/cache/gsm8k_5shot_bge_small.npz",
    out_dir: str | Path = "benchmarks/results/routerbench_gsm8k",
    reports_dir: str | Path = "benchmarks/reports",
    seeds: list[int] | tuple[int, ...] = (0, 1, 2),
    pretrain_epochs: int = 12,
    stage2_steps: int = 240,
    batch_size: int = 64,
    routellm_epochs: int = 60,
    embed_backend: str = "bge_small",
    max_queries: int | None = None,
) -> dict[str, Any]:
    """Run JEPA vs RouteLLM on RouterBench GSM8K for both (Mistral vs GPT-4) and (Mistral vs GPT-3.5)."""
    t0 = time.perf_counter()
    cache = prepare_gsm8k_cache(
        pkl_path=pkl_path,
        cache_path=cache_path,
        embed_backend=embed_backend,
    )

    out_root = Path(out_dir)
    rep_root = Path(reports_dir)
    fig_dir = rep_root / "figures"
    out_root.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Dataset-wide honest cost & complementarity summary
    ds_stats = {
        "n_problems": int(len(cache["scores"])),
        "mistral_acc": float(cache["scores"][:, 0].mean()),
        "gpt4_acc": float(cache["scores"][:, 1].mean()),
        "gpt35_acc": float(cache["scores"][:, 2].mean()),
        "mistral_honest_mean_cost_usd": float(cache["honest_cost_usd"][:, 0].mean()),
        "gpt4_honest_mean_cost_usd": float(cache["honest_cost_usd"][:, 1].mean()),
        "gpt35_honest_mean_cost_usd": float(cache["honest_cost_usd"][:, 2].mean()),
        "mistral_right_gpt4_wrong_count": int((cache["scores"][:, 0] > cache["scores"][:, 1] + 1e-6).sum()),
        "mistral_right_gpt35_wrong_count": int((cache["scores"][:, 0] > cache["scores"][:, 2] + 1e-6).sum()),
    }

    pairs = [
        ("mistral_vs_gpt4", LLM_GPT4, "Mistral-7B vs GPT-4-1106-preview"),
        ("mistral_vs_gpt35", LLM_GPT35, "Mistral-7B vs GPT-3.5-turbo-1106"),
    ]

    all_results: dict[str, Any] = {
        "dataset_summary": ds_stats,
        "seeds": list(seeds),
        "pairs": {},
        "git_revision": get_git_revision(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    for pair_key, llm_id, pair_title in pairs:
        print(f"=== GSM8K Benchmark Pair: {pair_title} ===", flush=True)
        seed_rows: list[dict[str, Any]] = []
        seed0_curves: dict[str, Any] = {}

        for seed in seeds:
            seed = int(seed)
            seed_everything(seed)
            splits_p, _, pstats = build_pair_splits_from_cache(
                cache,
                llm_model=llm_id,
                seed=seed,
                max_queries=max_queries,
            )
            model_ids = [SLM_MODEL, llm_id]

            # Combine train-side (pretrain + train_sup) for RouteLLM & JEPA Stage-2 so BOTH see identical label budgets
            full_train_ds = RoutingDataset(
                list(splits_p.pretrain.records) + list(splits_p.train_sup.records),
                registry=splits_p.pretrain.registry,
                split_name="train_sup",
            )
            te_mat = splits_p.test.to_query_matrix(model_ids)
            te_meta = matrix_meta_for_dataset(splits_p.test, te_mat["query_ids"])
            acc_slm = te_mat["quality"][:, 0]
            acc_llm = te_mat["quality"][:, 1]
            cost_slm = te_mat["cost_usd"][:, 0]
            cost_llm = te_mat["cost_usd"][:, 1]

            # 1. RouteLLM Matrix Factorization
            routellm = RouteLLMMFRouter(
                dim=min(128, te_mat["query_emb"].shape[1]),
                epochs=routellm_epochs,
                seed=seed,
            ).fit(full_train_ds, SLM_MODEL, llm_id)
            rl_scores = routellm.predict_strong_win_rate(te_mat["query_emb"])
            rl_res = compute_pareto_and_aiq(rl_scores, acc_slm, acc_llm, cost_slm, cost_llm)

            # 2. JEPA Router (SIGReg + calibrated BCE, matching full train label budget)
            jcfg = ProjectConfig()
            jcfg.seed = seed
            jcfg.encoder.text_dim = te_mat["query_emb"].shape[1]
            jcfg.encoder.model_repr_type = "hybrid"
            jcfg.jepa.predictor_type = "film"
            jcfg.jepa.probabilistic_mode = "ensemble"
            jcfg.jepa.ensemble_size = 3
            jcfg.loss.regularizer = "sigreg"
            jcfg.loss.ranking_loss_weight = 0.0
            jcfg.validate()

            j_splits = copy.copy(splits_p)
            j_splits.train_sup = full_train_ds
            bundle = TrainingOrchestrator(jcfg).run(
                j_splits,
                model_ids,
                pretrain_epochs=pretrain_epochs,
                stage2_steps=stage2_steps,
                batch_size=batch_size,
            )
            j_batch = bundle.router.predict_all_models(te_mat["query_emb"], query_meta=te_meta)

            # Quality-difference score & Cost-aware efficiency score
            q_diff = j_batch.quality_mean[:, 1] - j_batch.quality_mean[:, 0]
            c_diff_hat = np.maximum(j_batch.pred_cost_usd[:, 1] - j_batch.pred_cost_usd[:, 0], 1e-7)
            j_eff_score = q_diff / c_diff_hat

            j_diff_res = compute_pareto_and_aiq(q_diff, acc_slm, acc_llm, cost_slm, cost_llm)
            j_eff_res = compute_pareto_and_aiq(j_eff_score, acc_slm, acc_llm, cost_slm, cost_llm)

            seed_rows.append({
                "seed": seed,
                "stats": pstats,
                "RouteLLM": rl_res["aiq"],
                "JEPA (Δŷ)": j_diff_res["aiq"],
                "JEPA (Δŷ/Δĉ)": j_eff_res["aiq"],
                "Random": rl_res["random_aiq"],
                "Oracle": rl_res["oracle_aiq"],
            })
            if seed == int(seeds[0]):
                seed0_curves = {
                    "RouteLLM": rl_res,
                    "JEPA (Δŷ)": j_diff_res,
                    "JEPA (Δŷ/Δĉ)": j_eff_res,
                    "slm_pt": (pstats["mistral_cost_test"], pstats["mistral_acc_test"]),
                    "llm_pt": (pstats["llm_cost_test"], pstats["llm_acc_test"]),
                }

        agg: dict[str, dict[str, float]] = {}
        for m in ("RouteLLM", "JEPA (Δŷ)", "JEPA (Δŷ/Δĉ)", "Random", "Oracle"):
            vals = [float(r[m]) for r in seed_rows]
            agg[m] = bootstrap_ci(vals, n_bootstrap=500, seed=0)

        all_results["pairs"][pair_key] = {
            "title": pair_title,
            "llm_model": llm_id,
            "per_seed": seed_rows,
            "aggregated_aiq": agg,
            "seed0_curves": seed0_curves,
        }

    all_results["wall_time_sec"] = float(time.perf_counter() - t0)
    (out_root / "gsm8k_aiq_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    _plot_gsm8k_pareto(all_results, fig_dir / "gsm8k_pareto_jepa_vs_routellm.png")
    _write_gsm8k_report(all_results, rep_root / "gsm8k_aiq_report.md")
    return all_results


def _plot_gsm8k_pareto(results: dict[str, Any], out_path: Path) -> None:
    pair_keys = ["mistral_vs_gpt4", "mistral_vs_gpt35"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, pk in zip(axes, pair_keys):
        pdata = results["pairs"][pk]
        c0 = pdata["seed0_curves"]
        agg = pdata["aggregated_aiq"]
        slm_pt = c0["slm_pt"]
        llm_pt = c0["llm_pt"]

        # Random diagonal baseline
        ax.plot(
            [slm_pt[0] * 1000.0, llm_pt[0] * 1000.0],
            [slm_pt[1], llm_pt[1]],
            linestyle="--",
            color="#7f8c8d",
            lw=1.5,
            label=f"Random (AIQ={agg['Random']['mean']:.4f})",
        )
        for m, color, ls in (
            ("RouteLLM", "#d95f02", "-"),
            ("JEPA (Δŷ)", "#1b9e77", "-"),
            ("JEPA (Δŷ/Δĉ)", "#7570b3", "-."),
        ):
            curve = c0[m]
            ax.plot(
                np.asarray(curve["pareto_cost"]) * 1000.0,
                curve["pareto_acc"],
                color=color,
                linestyle=ls,
                lw=2.3,
                marker="o",
                ms=3.2,
                label=f"{m} (AIQ={agg[m]['mean']:.4f})",
            )
        ax.scatter([slm_pt[0] * 1000.0], [slm_pt[1]], s=75, color="black", zorder=10, label="Mistral-7B (SLM)")
        ax.scatter([llm_pt[0] * 1000.0], [llm_pt[1]], s=90, marker="*", color="black", zorder=10, label="Target LLM")
        ax.set_title(pdata["title"])
        ax.set_xlabel("Mean Cost ($ per 1,000 queries, honest tokenizers)")
        ax.set_ylabel("GSM8K Accuracy (↑)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("RouterBench 5-Shot GSM8K: Cost–Accuracy Pareto Frontier (JEPA vs RouteLLM)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_gsm8k_report(results: dict[str, Any], path: Path) -> None:
    ds = results["dataset_summary"]
    lines = [
        "# JEPA vs. RouteLLM on RouterBench 5-Shot GSM8K",
        "",
        f"- **Completed UTC:** `{results['completed_utc']}` | **Git:** `{results['git_revision']}` | **Wall Time:** `{results['wall_time_sec']:.1f}s`",
        f"- **Dataset:** Official `withmartian/routerbench` (`routerbench_5shot.pkl`, `eval_name == 'grade-school-math'`, `N = {ds['n_problems']}` problems, 3 seeds `[0, 1, 2]` with 80/20 prompt-disjoint splits).",
        f"- **Honest Recomputed List-Price Costs:** SentencePiece `MistralTokenizer.v1` (`$0.20 / $0.20` per 1M tokens) and `tiktoken` `cl100k_base` (`GPT-4`: `$10 / $30`; `GPT-3.5`: `$1 / $2`), computed directly on full 5-shot prompts + `|model_response`.",
        "",
        "## Dataset Baseline Accuracy & Honest Cost Summary",
        "",
        "| Model | Role | GSM8K Accuracy | Recomputed Mean Cost / Query | Mistral Right & LLM Wrong |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| `mistralai/mistral-7b-chat` | SLM | {ds['mistral_acc']:.4f} | \\${ds['mistral_honest_mean_cost_usd']:.6f} | — |",
        f"| `gpt-4-1106-preview` | LLM (Wide Gap) | {ds['gpt4_acc']:.4f} | \\${ds['gpt4_honest_mean_cost_usd']:.6f} | {ds['mistral_right_gpt4_wrong_count']} ({100*ds['mistral_right_gpt4_wrong_count']/ds['n_problems']:.2f}%) |",
        f"| `gpt-3.5-turbo-1106` | LLM (Close Call) | {ds['gpt35_acc']:.4f} | \\${ds['gpt35_honest_mean_cost_usd']:.6f} | {ds['mistral_right_gpt35_wrong_count']} ({100*ds['mistral_right_gpt35_wrong_count']/ds['n_problems']:.2f}%) |",
        "",
        "## AIQ Table (Area Under Accuracy–Cost Pareto Frontier, Normalized Budget [c_SLM, c_LLM])",
        "",
    ]
    for pk in ("mistral_vs_gpt4", "mistral_vs_gpt35"):
        pdata = results["pairs"][pk]
        agg = pdata["aggregated_aiq"]
        rnd = agg["Random"]["mean"]
        lines.extend([
            f"### {pdata['title']}",
            "",
            "| Method | AIQ (↑) | AIQ Gain vs Random |",
            "| --- | ---: | ---: |",
        ])
        for m in ("Oracle", "JEPA (Δŷ)", "JEPA (Δŷ/Δĉ)", "RouteLLM", "Random"):
            st = agg[m]
            lines.append(f"| `{m}` | {st['mean']:.4f} ± {st['std']:.4f} | {st['mean'] - rnd:+.4f} |")
        lines.append("")

    lines.extend([
        "## Cost–Accuracy Pareto Frontier",
        "",
        "![GSM8K Pareto Frontier](figures/gsm8k_pareto_jepa_vs_routellm.png)",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
