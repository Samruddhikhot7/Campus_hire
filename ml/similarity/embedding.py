"""Text embeddings for the semantic signal, behind the `EmbeddingModel` interface.

The default is frozen `bert-base-uncased`, mean-pooled over the last hidden layer. Texts longer
than the model's 512-token window are split into consecutive chunks of up to 510 word pieces
(plus [CLS] and [SEP]); the text vector is the token-weighted mean of the chunk vectors,
L2-normalised. Any Hugging Face encoder that works with mean pooling (a sentence-embedding
model other than MiniLM, CLAUDE.md) can be swapped in by configuration:

  SIMILARITY_EMBEDDING_MODEL   path of a local model directory (baked into the image)
  SIMILARITY_EMBEDDING_CACHE   optional directory for the on-disk cache

Models load with `local_files_only=True`: no network call, ever, at request time.
`CachedEmbedding` keys vectors by SHA-256 of (model version, text), in memory and optionally
on disk, so a résumé section or posting embedded once is never embedded again.
"""

import hashlib
import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

MAX_TOKENS = 512
SPECIAL_TOKENS = 2  # [CLS] and [SEP]
BATCH_SIZE = 8
MEMORY_CACHE_ITEMS = 4096
FORBIDDEN_MODEL_MARKERS = ("minilm",)  # CLAUDE.md stack rule
DEFAULT_MODEL_DIR = "/srv/models/hf/bert-base-uncased"


class EmbeddingModel(Protocol):
    """Maps texts to L2-normalised vectors. `model_version` changes when the vectors would."""

    model_version: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class EmbeddingConfigError(RuntimeError):
    pass


def chunk_token_ids(ids: Sequence[int], max_tokens: int = MAX_TOKENS) -> list[list[int]]:
    """Consecutive chunks that fit the window once [CLS] and [SEP] are added."""
    size = max_tokens - SPECIAL_TOKENS
    if size <= 0:
        raise ValueError("max_tokens must leave room for the special tokens")
    return [list(ids[i : i + size]) for i in range(0, len(ids), size)] or [[]]


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class HfMeanPoolEmbedding:
    """Frozen encoder, mean pooling over non-padding tokens, chunked to the window."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        tokenizer: Any = None,
        model: Any = None,
        max_tokens: int = MAX_TOKENS,
        device: str = "cpu",
    ) -> None:
        name = str(model_dir)
        if any(marker in name.casefold() for marker in FORBIDDEN_MODEL_MARKERS):
            raise EmbeddingConfigError(f"{name}: MiniLM models are not allowed (CLAUDE.md)")
        import torch

        self._torch = torch
        if tokenizer is None or model is None:
            from transformers import AutoModel, AutoTokenizer
            from transformers.utils import logging as hf_logging

            # Expected and harmless: the unused pretraining head, and long inputs (chunked here).
            hf_logging.set_verbosity_error()

            path = Path(model_dir)
            if not path.is_dir():
                raise EmbeddingConfigError(f"embedding model directory not found: {path}")
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModel.from_pretrained(path, local_files_only=True)
            revision_file = path / "REVISION"
            self.revision = revision_file.read_text().strip() if revision_file.is_file() else None
            pin = self.revision[:12] if self.revision else "unpinned"
            self.model_version = f"{path.name}@{pin}:meanpool-{max_tokens}"
        else:
            self.revision = None
            self.model_version = f"{name}:meanpool-{max_tokens}"
        if device != "cpu":  # e.g. "cuda" for the latency measurement
            model.to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.tokenizer = tokenizer
        self.model = model
        self.max_tokens = max_tokens
        self.device = device

    def _chunks(self, text: str) -> list[list[int]]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        return [[cls, *chunk, sep] for chunk in chunk_token_ids(ids, self.max_tokens)]

    def _forward(self, chunks: list[list[int]]) -> np.ndarray:
        torch = self._torch
        longest = max(len(c) for c in chunks)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.tensor([c + [pad] * (longest - len(c)) for c in chunks]).to(self.device)
        mask = torch.tensor([[1] * len(c) + [0] * (longest - len(c)) for c in chunks]).to(
            self.device
        )
        with torch.inference_mode():
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        summed = (hidden * mask.unsqueeze(-1)).sum(dim=1)
        return (summed / mask.sum(dim=1, keepdim=True)).cpu().numpy().astype(np.float32)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Chunks of all texts are batched together, shortest first (padding is masked, so the
        result does not depend on the batch), then averaged per text weighted by length."""
        chunks = [(i, c) for i, text in enumerate(texts) for c in self._chunks(text)]
        order = sorted(range(len(chunks)), key=lambda k: len(chunks[k][1]))
        dim = int(self.model.config.hidden_size) if hasattr(self.model, "config") else None
        sums: dict[int, np.ndarray] = {}
        weights = np.zeros(len(texts), dtype=np.float32)
        for start in range(0, len(order), BATCH_SIZE):
            batch = [chunks[k] for k in order[start : start + BATCH_SIZE]]
            vectors = self._forward([c for _, c in batch])
            for (i, c), vector in zip(batch, vectors, strict=True):
                sums[i] = sums.get(i, 0) + vector * len(c)
                weights[i] += len(c)
        width = dim or next(iter(sums.values())).shape[0]
        out = np.vstack([sums.get(i, np.zeros(width, dtype=np.float32)) for i in range(len(texts))])
        return l2_normalise(out / np.maximum(weights, 1)[:, None])


class CachedEmbedding:
    """Memoises another EmbeddingModel by SHA-256 of (model version, text)."""

    def __init__(self, inner: EmbeddingModel, cache_dir: str | Path | None = None) -> None:
        self.inner = inner
        self.model_version = inner.model_version
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self.misses = 0

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_version}\0{text}".encode()).hexdigest()

    def _get(self, key: str) -> np.ndarray | None:
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]
        if self.cache_dir and (self.cache_dir / f"{key}.npy").is_file():
            vector = np.load(self.cache_dir / f"{key}.npy")
            self._put(key, vector, persist=False)
            return vector
        return None

    def has(self, text: str) -> bool:
        """True if `text` is cached (in memory or on disk); nothing is computed."""
        return self._get(self.key(text)) is not None

    def _put(self, key: str, vector: np.ndarray, *, persist: bool = True) -> None:
        self._memory[key] = vector
        self._memory.move_to_end(key)
        while len(self._memory) > MEMORY_CACHE_ITEMS:
            self._memory.popitem(last=False)
        if persist and self.cache_dir:
            tmp = self.cache_dir / f"{key}.tmp.npy"
            np.save(tmp, vector)
            tmp.replace(self.cache_dir / f"{key}.npy")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self.key(t) for t in texts]
        found = {k: v for k in keys if (v := self._get(k)) is not None}
        todo = list(dict.fromkeys(t for t, k in zip(texts, keys, strict=True) if k not in found))
        if todo:
            self.misses += len(todo)
            for text, vector in zip(todo, self.inner.embed(todo), strict=True):
                found[self.key(text)] = vector
                self._put(self.key(text), vector)
        return np.vstack([found[k] for k in keys])


def embedding_from_env() -> CachedEmbedding:
    model_dir = os.environ.get("SIMILARITY_EMBEDDING_MODEL", DEFAULT_MODEL_DIR)
    return CachedEmbedding(
        HfMeanPoolEmbedding(model_dir), os.environ.get("SIMILARITY_EMBEDDING_CACHE") or None
    )
