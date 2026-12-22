from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import faiss

from backend.app.rag.chunker import PolicyChunk, chunk_documents
from backend.app.rag.embeddings import EmbeddingProvider
from backend.app.rag.loader import PolicyDocument


class FaissPolicyIndex:
    """FAISS inner-product (cosine) vector index paired with chunk attribution metadata."""

    def __init__(
        self,
        *,
        index: faiss.Index,
        chunks: list[PolicyChunk],
        embedder: EmbeddingProvider,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def build_from_documents(
        cls,
        docs: list[PolicyDocument],
        embedder: EmbeddingProvider,
        *,
        max_chars: int = 420,
        overlap: int = 60,
    ) -> FaissPolicyIndex:
        chunks = chunk_documents(docs, max_chars=max_chars, overlap=overlap)
        if not chunks:
            raise ValueError("Cannot build FAISS index from zero chunks.")

        vectors = embedder.encode([chunk.text for chunk in chunks])
        index = faiss.IndexFlatIP(embedder.dimension)
        index.add(vectors)
        return cls(index=index, chunks=chunks, embedder=embedder)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "policies.index"))
        metadata_payload = {
            "embedding_model": self.embedder.model_name,
            "dimension": self.embedder.dimension,
            "chunk_count": len(self.chunks),
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        (index_dir / "chunks_metadata.json").write_text(
            json.dumps(metadata_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: Path, embedder: EmbeddingProvider) -> FaissPolicyIndex:
        index_file = index_dir / "policies.index"
        meta_file = index_dir / "chunks_metadata.json"
        if not index_file.is_file() or not meta_file.is_file():
            raise FileNotFoundError(f"FAISS index files missing in {index_dir}")

        index = faiss.read_index(str(index_file))
        raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if int(raw_meta.get("dimension", -1)) != embedder.dimension:
            raise ValueError(
                f"FAISS index dimension {raw_meta.get('dimension')} does not match "
                f"embedder dimension {embedder.dimension}."
            )

        chunks = [PolicyChunk(**item) for item in raw_meta.get("chunks", [])]
        return cls(index=index, chunks=chunks, embedder=embedder)

    def search(self, query: str, *, top_k: int = 4) -> list[tuple[PolicyChunk, float]]:
        cleaned = query.strip()
        if not cleaned or not self.chunks:
            return []

        k = min(max(1, top_k), len(self.chunks))
        query_vec = self.embedder.encode([cleaned])
        scores, indices = self.index.search(query_vec, k)

        results: list[tuple[PolicyChunk, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[int(idx)], float(score)))
        return results
