from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.llm.base import LLMResult, ToolCall
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.rag.chunker import chunk_document, chunk_documents
from backend.app.rag.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents
from backend.app.rag.retriever import PolicyRetriever, RAGIndexUnavailableError
from backend.app.services.session_store import SessionData
from backend.scripts.seed_database import seed_database


KB_DIR = Path(__file__).resolve().parents[1] / "app" / "knowledge_base"
FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


def test_load_policy_documents_loads_all_seven_and_deduplicates(tmp_path: Path):
    docs = load_policy_documents(KB_DIR)
    assert len(docs) == 7
    categories = {d.category for d in docs}
    assert categories == {
        "shipping_policy",
        "return_policy",
        "refund_policy",
        "cancellation_policy",
        "payment_faq",
        "product_faqs",
        "warranty_policy",
    }

    # Verify deduplication keeps newer version for duplicate doc_id
    (tmp_path / "a.md").write_text(
        "---\ndoc_id: POL-DUP\ncategory: test\nversion: 1.0\neffective_date: 2025-01-01\n---\n# Old\n## S\nOld text\n",
        encoding="utf-8",
    )
    (tmp_path / "b.md").write_text(
        "---\ndoc_id: POL-DUP\ncategory: test\nversion: 2.0\neffective_date: 2026-01-01\n---\n# New\n## S\nNew text\n",
        encoding="utf-8",
    )
    deduped = load_policy_documents(tmp_path)
    assert len(deduped) == 1
    assert deduped[0].version == "2.0"
    assert "New text" in deduped[0].content


def test_chunk_document_preserves_sections_and_overlap():
    docs = load_policy_documents(KB_DIR)
    shipping = next(d for d in docs if d.category == "shipping_policy")
    chunks = chunk_document(shipping, max_chars=220, overlap=40)
    assert len(chunks) >= 3
    assert all(c.doc_id == "POL-SHIP-001" for c in chunks)
    assert any(c.section == "Delivery Timelines" for c in chunks)
    assert any(c.section == "Shipping Charges" for c in chunks)


def test_faiss_index_build_save_load_and_dimension_check(tmp_path: Path):
    docs = load_policy_documents(KB_DIR)
    embedder = HashingEmbedder(dimension=128)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)
    assert len(index.chunks) >= 15

    index_dir = tmp_path / "faiss_index"
    index.save(index_dir)
    assert (index_dir / "policies.index").is_file()
    assert (index_dir / "chunks_metadata.json").is_file()

    loaded = FaissPolicyIndex.load(index_dir, embedder)
    assert len(loaded.chunks) == len(index.chunks)

    hits = loaded.search("shipping standard delivery business days", top_k=3)
    assert len(hits) == 3
    assert hits[0][0].category == "shipping_policy"

    with pytest.raises(ValueError, match="dimension"):
        FaissPolicyIndex.load(index_dir, HashingEmbedder(dimension=64))


def test_policy_retriever_threshold_category_filter_and_normalizer():
    docs = load_policy_documents(KB_DIR)
    embedder = HashingEmbedder(dimension=256)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)

    strict_retriever = PolicyRetriever(
        policy_index=index,
        min_similarity_threshold=0.95,
        top_k=4,
    )
    none_res = strict_retriever.retrieve("completely unrelated astrophysics supernova")
    assert none_res["found"] is False
    assert none_res["confidence"] == "none"
    assert none_res["passages"] == []

    # Query normalizer hook translates/normalizes non-English query into English search terms
    normalizer_retriever = PolicyRetriever(
        policy_index=index,
        min_similarity_threshold=0.10,
        top_k=3,
        query_normalizer=lambda q: "cancel order pending processing" if "cancel" in q else q,
    )
    filtered_res = normalizer_retriever.retrieve("Mera order cancel ho sakta hai?", category_filter="cancellation_policy")
    assert filtered_res["found"] is True
    assert all(p["category"] == "cancellation_policy" for p in filtered_res["passages"])


def test_orchestrator_search_faq_grounding_and_rag_error(sqlite_session: Session):
    seed_database(sqlite_session, now=FIXED_NOW)
    docs = load_policy_documents(KB_DIR)
    embedder = HashingEmbedder(dimension=256)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)
    retriever = PolicyRetriever(policy_index=index, min_similarity_threshold=0.10, top_k=3)

    session = SessionData(session_id="sess-rag-1", verified_customer_id="CUST101")
    mock_llm = MockLLMProvider(
        responses=[
            LLMResult(
                tool_calls=[ToolCall(name="search_faq", arguments={"question": "electronics return window 14 days"})]
            ),
            LLMResult(content="Electronics items have a 14-day return window from the delivery date."),
        ]
    )
    orchestrator = AgentOrchestrator(
        llm_provider=mock_llm,
        faq_retriever=retriever.retrieve,
        clock=lambda: FIXED_NOW,
    )
    res = asyncio.run(
        orchestrator.run_turn(session=session, user_text="What is the electronics return window?", db=sqlite_session)
    )
    assert "search_faq" in res.tools_used
    assert len(res.sources) >= 1
    assert any(s["doc_id"] == "POL-RET-001" for s in res.sources)

    # Check that <policy_context> was passed to the LLM in the tool message
    second_call_messages = mock_llm.recorded_calls[1][0]
    tool_msgs = [m for m in second_call_messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert "<policy_context>" in tool_msgs[0].content

    # Simulate RAG unavailable failure
    def broken_retriever(_q: str, _cat: str | None = None):
        raise RAGIndexUnavailableError("Missing index")

    mock_err = MockLLMProvider(
        responses=[
            LLMResult(tool_calls=[ToolCall(name="search_faq", arguments={"question": "shipping policy"})]),
            LLMResult(content="I cannot access policy documents right now; would you like human support?"),
        ]
    )
    orch_err = AgentOrchestrator(
        llm_provider=mock_err,
        faq_retriever=broken_retriever,
        clock=lambda: FIXED_NOW,
    )
    err_res = asyncio.run(
        orch_err.run_turn(session=session, user_text="What is shipping?", db=sqlite_session)
    )
    assert err_res.tool_results[0].error_code == "RAG_INDEX_UNAVAILABLE"


def test_real_sentence_transformer_faiss_retrieval():
    docs = load_policy_documents(KB_DIR)
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)
    retriever = PolicyRetriever(policy_index=index, min_similarity_threshold=0.35, top_k=4)

    res_ship = retriever.retrieve("How long does standard delivery take?")
    assert res_ship["found"] is True
    assert any(p["category"] == "shipping_policy" for p in res_ship["passages"])

    res_voucher = retriever.retrieve("Can I return a digital gift voucher?")
    assert res_voucher["found"] is True
    assert any(p["category"] == "return_policy" for p in res_voucher["passages"])

    res_oos = retriever.retrieve("What is the weather forecast in Tokyo tomorrow?")
    assert res_oos["found"] is False
    assert res_oos["confidence"] == "none"
