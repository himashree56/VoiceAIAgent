from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any

from backend.app.multilingual.language import normalize_policy_query
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents


class RAGIndexUnavailableError(RuntimeError):
    """Raised when the RAG index or embedding model cannot be loaded."""


class PolicyRetriever:
    """Thresholded policy retriever returning grounded passages and internal source attribution."""

    def __init__(
        self,
        *,
        policy_index: FaissPolicyIndex,
        min_similarity_threshold: float = 0.35,
        top_k: int = 4,
        query_normalizer: Callable[[str], str] | None = None,
    ) -> None:
        self._index = policy_index
        self._threshold = min_similarity_threshold
        self._top_k = top_k
        self._query_normalizer = query_normalizer

    @property
    def min_similarity_threshold(self) -> float:
        return self._threshold

    def retrieve(self, question: str, category_filter: str | None = None) -> dict[str, Any]:
        cleaned = question.strip()
        if not cleaned:
            return {
                "found": False,
                "passages": [],
                "confidence": "none",
                "threshold_used": self._threshold,
            }

        search_query = self._query_normalizer(cleaned) if self._query_normalizer else cleaned
        fetch_k = self._top_k * 2 if category_filter else self._top_k
        raw_hits = self._index.search(search_query, top_k=fetch_k)

        filtered: list[dict[str, Any]] = []
        for chunk, score in raw_hits:
            if category_filter and chunk.category != category_filter:
                continue
            if score < self._threshold:
                continue
            filtered.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "category": chunk.category,
                    "section": chunk.section,
                    "version": chunk.version,
                    "content": chunk.text,
                    "score": round(score, 4),
                }
            )
            if len(filtered) >= self._top_k:
                break

        if not filtered:
            return {
                "found": False,
                "passages": [],
                "confidence": "none",
                "threshold_used": self._threshold,
            }

        top_score = filtered[0]["score"]
        confidence = "high" if top_score >= (self._threshold + 0.15) else "low"
        return {
            "found": True,
            "passages": filtered,
            "confidence": confidence,
            "threshold_used": self._threshold,
        }


class LazyPolicyRetriever:
    """Thread-safe lazy loader that loads or builds the FAISS index only when search_faq is called."""

    def __init__(
        self,
        *,
        kb_dir: Path,
        index_dir: Path,
        embedding_model: str,
        min_similarity_threshold: float = 0.35,
        top_k: int = 4,
    ) -> None:
        self._kb_dir = kb_dir
        self._index_dir = index_dir
        self._embedding_model = embedding_model
        self._threshold = min_similarity_threshold
        self._top_k = top_k
        self._lock = threading.Lock()
        self._retriever: PolicyRetriever | None = None

    def _ensure_loaded(self) -> PolicyRetriever:
        if self._retriever is not None:
            return self._retriever

        with self._lock:
            if self._retriever is not None:
                return self._retriever
            try:
                embedder = SentenceTransformerEmbedder(self._embedding_model, local_files_only=True)
                if (self._index_dir / "policies.index").is_file() and (
                    self._index_dir / "chunks_metadata.json"
                ).is_file():
                    policy_index = FaissPolicyIndex.load(self._index_dir, embedder)
                else:
                    docs = load_policy_documents(self._kb_dir)
                    policy_index = FaissPolicyIndex.build_from_documents(docs, embedder)
                    policy_index.save(self._index_dir)

                self._retriever = PolicyRetriever(
                    policy_index=policy_index,
                    min_similarity_threshold=self._threshold,
                    top_k=self._top_k,
                    query_normalizer=normalize_policy_query,
                )
            except Exception as exc:
                raise RAGIndexUnavailableError(f"RAG retrieval unavailable: {exc}") from exc

            return self._retriever

    def warmup(self) -> None:
        """Eagerly load embeddings and FAISS index (safe for background startup warmup)."""
        self._ensure_loaded()

    def retrieve(self, question: str, category_filter: str | None = None) -> dict[str, Any]:
        retriever = self._ensure_loaded()
        return retriever.retrieve(question, category_filter=category_filter)
