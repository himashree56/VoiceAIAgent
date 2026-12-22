"""Build and persist the FAISS policy index from backend/app/knowledge_base/*.md."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import load_app_settings
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents


def build_and_save_index() -> tuple[int, int, Path]:
    settings = load_app_settings()
    kb_dir = Path(settings.rag_kb_dir)
    index_dir = Path(settings.rag_index_dir)

    docs = load_policy_documents(kb_dir)
    embedder = SentenceTransformerEmbedder(settings.rag_embedding_model, local_files_only=True)
    policy_index = FaissPolicyIndex.build_from_documents(docs, embedder)
    policy_index.save(index_dir)
    return len(docs), len(policy_index.chunks), index_dir


if __name__ == "__main__":
    doc_count, chunk_count, out_dir = build_and_save_index()
    print(f"Built FAISS index: {doc_count} documents -> {chunk_count} chunks saved to {out_dir}")
