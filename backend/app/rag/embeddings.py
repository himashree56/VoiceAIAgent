from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import os
import re

import numpy as np


class EmbeddingProvider(ABC):
    """Abstract text embedding provider producing L2-normalized float32 vectors."""

    model_name: str
    dimension: int

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into shape (len(texts), dimension) L2-normalized float32 array."""


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Local sentence-transformers embedding provider (avoids TensorFlow import overhead)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        local_files_only: bool = True,
    ) -> None:
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, local_files_only=local_files_only)
        except Exception:
            if local_files_only:
                self._model = SentenceTransformer(model_name)
            else:
                raise
        dim = self._model.get_sentence_embedding_dimension()
        self.dimension = int(dim or 384)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder(EmbeddingProvider):
    """Fast deterministic token-hashing embedder for offline unit tests without PyTorch."""

    def __init__(self, dimension: int = 256) -> None:
        self.model_name = "deterministic-hashing-v1"
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9\u0900-\u097f\u0c00-\u0c7f]+", text.lower())
            for token in tokens:
                digest = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little")
                matrix[row_idx, digest % self.dimension] += 1.0
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return matrix
