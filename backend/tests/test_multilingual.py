from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.core.config import AppSettings
from backend.app.db.base import Base
from backend.app.llm.base import LLMResult, ToolCall
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.main import create_app
from backend.app.multilingual.language import detect_language, normalize_policy_query
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents
from backend.app.rag.retriever import PolicyRetriever
from backend.app.services.session_store import InMemorySessionStore, SessionData
from backend.scripts.seed_database import seed_database


KB_DIR = Path(__file__).resolve().parents[1] / "app" / "knowledge_base"
FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)


def _create_seeded_sqlite_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as session:
        seed_database(session, now=FIXED_NOW)
    return engine, factory


def test_language_detection_scripts_and_code_switching():
    en = detect_language("Where is my order ORD1005?")
    assert en.language == "en" and en.speech_locale == "en-IN"

    hi = detect_language("मेरा ऑर्डर ORD1005 कहाँ है?")
    assert hi.language == "hi" and hi.speech_locale == "hi-IN" and hi.method == "script"
    assert hi.is_code_switched is True

    te = detect_language("నా ఆర్డర్ ORD1005 ఎక్కడ ఉంది?")
    assert te.language == "te" and te.speech_locale == "te-IN" and te.method == "script"

    hinglish = detect_language("Mera order ORD1005 kaha hai?")
    assert hinglish.language == "hi" and hinglish.method == "code_switch"
    assert hinglish.is_code_switched is True

    tenglish = detect_language("Naa order ekkada undi?")
    assert tenglish.language == "te" and tenglish.method == "code_switch"
    assert tenglish.is_code_switched is True

    explicit = detect_language("ORD1005 status", preference="te")
    assert explicit.language == "te" and explicit.method == "explicit"


def test_multilingual_query_normalization_improves_real_faiss_retrieval():
    docs = load_policy_documents(KB_DIR)
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)
    retriever = PolicyRetriever(
        policy_index=index,
        min_similarity_threshold=0.30,
        top_k=4,
        query_normalizer=normalize_policy_query,
    )

    hi_res = retriever.retrieve("लैपटॉप की रिटर्न पॉलिसी क्या है?")
    assert hi_res["found"] is True
    assert any(p["category"] == "return_policy" for p in hi_res["passages"])

    te_res = retriever.retrieve("నా ఆర్డర్ డెలివరీ ఎప్పుడు వస్తుంది?")
    assert te_res["found"] is True
    assert any(p["category"] == "shipping_policy" for p in te_res["passages"])

    hinglish_res = retriever.retrieve("Mera order cancel ho sakta hai kya?")
    assert hinglish_res["found"] is True
    assert any(p["category"] == "cancellation_policy" for p in hinglish_res["passages"])


def test_orchestrator_language_switching_preserves_context_and_localized_confirmations(
    sqlite_session: Session,
):
    seed_database(sqlite_session, now=FIXED_NOW)
    session = SessionData(session_id="sess-multi-1", verified_customer_id="CUST101")

    mock_llm = MockLLMProvider(
        responses=[
            # Turn 1 (English): look up ORD1001
            LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1001"})]),
            LLMResult(content="Your order ORD1001 was delivered on December 15."),
            # Turn 2 (Hindi): request return on ORD1001 -> blocked for confirmation
            LLMResult(
                tool_calls=[
                    ToolCall(
                        name="initiate_return",
                        arguments={
                            "order_id": "ORD1001",
                            "return_reason": "Audio issue",
                            "customer_confirmation": True,
                        },
                    )
                ]
            ),
            LLMResult(content="कृपया पुष्टि करें कि आप ऑर्डर ORD1001 वापस करना चाहते हैं?"),
            # Turn 3 (Telugu): confirm with "అవును" -> context preserved & return executed
            LLMResult(
                tool_calls=[
                    ToolCall(
                        name="initiate_return",
                        arguments={
                            "order_id": "ORD1001",
                            "return_reason": "Audio issue",
                            "customer_confirmation": True,
                        },
                    )
                ]
            ),
            LLMResult(content="మీ ఆర్డర్ ORD1001 కోసం రిటర్న్ అభ్యర్థన ప్రారంభించబడింది."),
        ]
    )
    orch = AgentOrchestrator(llm_provider=mock_llm, clock=lambda: FIXED_NOW)

    r1 = asyncio.run(orch.run_turn(session=session, user_text="Where is ORD1001?", db=sqlite_session))
    assert r1.language == "en"
    assert r1.active_order_id == "ORD1001"

    r2 = asyncio.run(
        orch.run_turn(session=session, user_text="मुझे इसे रिटर्न करना है", db=sqlite_session)
    )
    assert r2.language == "hi"
    assert r2.speech_locale == "hi-IN"
    assert r2.pending_confirmation is not None
    assert "Hindi" in mock_llm.recorded_calls[2][0][0].content

    r3 = asyncio.run(orch.run_turn(session=session, user_text="అవును", db=sqlite_session))
    assert r3.language == "te"
    assert r3.speech_locale == "te-IN"
    assert r3.pending_confirmation is None
    assert r3.tool_results[0].success is True
    assert "Telugu" in mock_llm.recorded_calls[4][0][0].content


def test_orchestrator_localized_human_escalation_and_language_patch_endpoint():
    engine, factory = _create_seeded_sqlite_factory()
    try:
        mock_llm = MockLLMProvider(
            responses=[
                LLMResult(content="आपका सत्र हिंदी में सेट है।"),
            ]
        )
        app = create_app(
            settings=AppSettings(llm_provider="mock"),
            session_store=InMemorySessionStore(),
            db_session_factory=factory,
            llm_provider=mock_llm,
        )

        with TestClient(app) as client:
            sid = client.post("/api/sessions").json()["session_id"]

            patch_res = client.patch(
                f"/api/sessions/{sid}/language",
                json={"language_preference": "te"},
            )
            assert patch_res.status_code == 200
            assert patch_res.json()["language_preference"] == "te"
            assert patch_res.json()["detected_language"] == "te"

            # Telugu escalation request returns localized Telugu escalation text + ticket
            esc_res = client.post(
                "/api/assistant/turn",
                json={"session_id": sid, "transcript": "మనిషి సహాయం కావాలి"},
            )
            assert esc_res.status_code == 200
            data = esc_res.json()
            assert data["escalated"] is True
            assert data["language"] == "te"
            assert data["speech_locale"] == "te-IN"
            assert "టికెట్" in data["reply"]
            assert data["ticket_id"] is not None
    finally:
        engine.dispose()
