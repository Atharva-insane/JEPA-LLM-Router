"""Pretrained semantic text encoders (Hugging Face BGE-base and deterministic test encoder)."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


class BaseTextEncoder(ABC):
    """Abstract interface for encoding query and response text into dense vectors."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of output embeddings."""

    @abstractmethod
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode a sequence of strings into shape (N, embedding_dim) float32 array."""


class HuggingFaceTextEncoder(BaseTextEncoder):
    """Configurable Hugging Face pretrained encoder (defaults to BAAI/bge-base-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        *,
        device: str = "cpu",
        pooling: str = "cls",
        normalize: bool = True,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = torch.device(device)
        self.pooling = pooling
        self.normalize = normalize
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(self.device)
        self.model.eval()
        self._dim = int(self.model.config.hidden_size)

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            tok = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**tok)
            if self.pooling == "cls":
                emb = out.last_hidden_state[:, 0]
            elif self.pooling == "mean":
                mask = tok["attention_mask"].unsqueeze(-1).float()
                emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            else:
                raise ValueError(f"Unsupported pooling mode {self.pooling!r}.")
            if self.normalize:
                emb = F.normalize(emb, p=2, dim=-1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


class HashingTextEncoder(BaseTextEncoder):
    """Lightweight deterministic n-gram hashing encoder for offline unit testing."""

    def __init__(self, dim: int = 64, normalize: bool = True) -> None:
        self._dim = dim
        self.normalize = normalize

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        del batch_size
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            ngrams = tokens + [f"{tokens[j]}_{tokens[j+1]}" for j in range(max(0, len(tokens) - 1))]
            for tok in ngrams:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self._dim
                sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
                out[i, idx] += sign
        if self.normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-8)
        return out.astype(np.float32)


def build_text_encoder(
    model_name: str = "BAAI/bge-base-en-v1.5",
    *,
    device: str = "cpu",
    dim_if_hashing: int = 64,
    local_files_only: bool = False,
) -> BaseTextEncoder:
    """Factory returning either a Hugging Face encoder or explicit hashing test encoder."""
    if model_name == "hashing":
        return HashingTextEncoder(dim=dim_if_hashing)
    return HuggingFaceTextEncoder(
        model_name=model_name,
        device=device,
        local_files_only=local_files_only,
    )
