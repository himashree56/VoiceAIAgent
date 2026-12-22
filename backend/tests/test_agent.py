from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.core.config import AppSettings
from backend.app.db.base import Base
from backend.app.llm.base import LLMMessage, LLMProviderError, LLMResult, ToolCall
from backend.app.llm.factory import create_llm_provider
from backend.app.llm.groq_provider import GroqProvider
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.llm.ollama_provider import OllamaProvider
from backend.app.main import create_app
from backend.app.services.session_store import InMemorySessionStore, SessionData
from backend.app.tools.common import ToolContext, ToolExecutionResult
from backend.app.tools.registry import RegisteredTool, ToolRegistry
from backend.scripts.seed_database import seed_database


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


def test_ollama_provider_parses_native_and_fallback_tool_calls_and_errors():
    async def _run():
        # 1. Native tool call
        def handler_native(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/chat"
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:3b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "get_order_status", "arguments": {"order_id": "ORD1005"}}}
                        ],
                    },
                },
            )

        client1 = httpx.AsyncClient(transport=httpx.MockTransport(handler_native))
        provider1 = OllamaProvider(client=client1)
        res1 = await provider1.chat([LLMMessage(role="user", content="Where is ORD1005?")])
        assert len(res1.tool_calls) == 1
        assert res1.tool_calls[0].name == "get_order_status"
        await client1.aclose()

        # 2. JSON fallback text tool call
        def handler_fallback(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:3b",
                    "message": {
                        "role": "assistant",
                        "content": '```json\n{"tool_name": "get_product_information", "arguments": {"query": "Flask"}}\n```',
                    },
                },
            )

        client2 = httpx.AsyncClient(transport=httpx.MockTransport(handler_fallback))
        provider2 = OllamaProvider(client=client2)
        res2 = await provider2.chat([LLMMessage(role="user", content="Tell me about Flask")])
        assert res2.tool_calls[0].name == "get_product_information"
        await client2.aclose()

        # 3. Timeout mapping
        def handler_timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Timed out", request=request)

        client3 = httpx.AsyncClient(transport=httpx.MockTransport(handler_timeout))
        provider3 = OllamaProvider(client=client3)
        with pytest.raises(LLMProviderError) as exc_info:
            await provider3.chat([LLMMessage(role="user", content="Hi")])
        assert exc_info.value.code == "TIMEOUT"
        assert exc_info.value.status_code == 504
        await client3.aclose()

    asyncio.run(_run())


def test_provider_factory_and_groq_missing_key():
    assert isinstance(create_llm_provider(AppSettings(llm_provider="ollama")), OllamaProvider)
    assert isinstance(create_llm_provider(AppSettings(llm_provider="groq")), GroqProvider)
    assert isinstance(create_llm_provider(AppSettings(llm_provider="mock")), MockLLMProvider)

    groq = GroqProvider(api_key=None)
    with pytest.raises(LLMProviderError) as exc_info:
        asyncio.run(groq.chat([LLMMessage(role="user", content="Hi")]))
    assert exc_info.value.code == "MISSING_API_KEY"


def test_orchestrator_tool_execution_and_two_step_return_confirmation(sqlite_session: Session):
    seed_database(sqlite_session, now=FIXED_NOW)
    session = SessionData(session_id="s-agent-1", verified_customer_id="CUST101")

    mock_llm = MockLLMProvider(
        responses=[
            # Turn 1: LLM tries to call initiate_return directly without prior customer confirmation
            LLMResult(
                tool_calls=[
                    ToolCall(
                        name="initiate_return",
                        arguments={
                            "order_id": "ORD1001",
                            "return_reason": "Changed mind",
                            "customer_confirmation": True,
                        },
                    )
                ]
            ),
            # Backend blocks with CONFIRMATION_REQUIRED, so LLM asks customer
            LLMResult(
                content="Your return for order ORD1001 qualifies for a refund of 4999 INR. Would you like me to confirm and submit it?"
            ),
            # Turn 2: Customer confirms; LLM calls initiate_return again
            LLMResult(
                tool_calls=[
                    ToolCall(
                        name="initiate_return",
                        arguments={
                            "order_id": "ORD1001",
                            "return_reason": "Changed mind",
                            "customer_confirmation": True,
                        },
                    )
                ]
            ),
            LLMResult(content="I have initiated your return for order ORD1001."),
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, clock=lambda: FIXED_NOW)

    # Turn 1
    turn1 = asyncio.run(
        orchestrator.run_turn(session=session, user_text="Please return ORD1001", db=sqlite_session)
    )
    assert "confirm" in turn1.reply.lower()
    assert turn1.pending_confirmation is not None
    assert turn1.tool_results[0].error_code == "CONFIRMATION_REQUIRED"

    # Turn 2 (explicit customer confirmation)
    turn2 = asyncio.run(
        orchestrator.run_turn(session=session, user_text="Yes, please proceed", db=sqlite_session)
    )
    assert "initiated your return" in turn2.reply.lower()
    assert turn2.pending_confirmation is None
    assert turn2.tool_results[0].success is True
    assert turn2.tool_results[0].data["return_id"].startswith("RET")


def test_orchestrator_negative_confirmation_cancels_pending_action(sqlite_session: Session):
    seed_database(sqlite_session, now=FIXED_NOW)
    session = SessionData(
        session_id="s-agent-neg",
        verified_customer_id="CUST101",
        pending_confirmation={"action": "initiate_return", "order_id": "ORD1001"},
    )
    mock_llm = MockLLMProvider()
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, clock=lambda: FIXED_NOW)

    res = asyncio.run(
        orchestrator.run_turn(session=session, user_text="No, don't do that", db=sqlite_session)
    )
    assert res.pending_confirmation is None
    assert "cancelled" in res.reply.lower()
    assert len(mock_llm.recorded_calls) == 0


def test_orchestrator_escalates_on_disputed_payment_and_explicit_human_request(sqlite_session: Session):
    seed_database(sqlite_session, now=FIXED_NOW)

    # 1. Payment dispute via tool result requires_escalation=True
    session1 = SessionData(session_id="s-esc-1", verified_customer_id="CUST103")
    mock1 = MockLLMProvider(
        responses=[
            LLMResult(
                tool_calls=[ToolCall(name="check_return_eligibility", arguments={"order_id": "ORD1006"})]
            )
        ]
    )
    orch1 = AgentOrchestrator(llm_provider=mock1, clock=lambda: FIXED_NOW)
    res1 = asyncio.run(
        orch1.run_turn(session=session1, user_text="Return ORD1006", db=sqlite_session)
    )
    assert res1.escalated is True
    assert res1.ticket_id is not None
    assert "escalate_to_human" in res1.tools_used

    # Follow-up turn on an already escalated session stays locked to human support
    follow_up = asyncio.run(
        orch1.run_turn(session=session1, user_text="Check another order", db=sqlite_session)
    )
    assert follow_up.escalated is True
    assert res1.ticket_id in follow_up.reply

    # 2. Explicit customer request for human representative
    session2 = SessionData(session_id="s-esc-2", verified_customer_id="CUST101")
    mock2 = MockLLMProvider()
    orch2 = AgentOrchestrator(llm_provider=mock2, clock=lambda: FIXED_NOW)
    res2 = asyncio.run(
        orch2.run_turn(session=session2, user_text="Let me speak to a human manager", db=sqlite_session)
    )
    assert res2.escalated is True
    assert res2.ticket_id is not None
    assert len(mock2.recorded_calls) == 0


def test_orchestrator_repairs_malformed_tool_json_and_escalates_on_repeated_db_failure(
    sqlite_session: Session,
):
    seed_database(sqlite_session, now=FIXED_NOW)

    # 1. Single malformed payload repaired cleanly
    session_repair = SessionData(session_id="s-repair", verified_customer_id="CUST101")
    mock_repair = MockLLMProvider(
        responses=[
            LLMResult(content="", malformed_tool_payload=True),
            LLMResult(content="Your order ORD1005 is in transit."),
        ]
    )
    orch_repair = AgentOrchestrator(llm_provider=mock_repair, clock=lambda: FIXED_NOW)
    repaired = asyncio.run(
        orch_repair.run_turn(session=session_repair, user_text="Where is my order?", db=sqlite_session)
    )
    assert repaired.escalated is False
    assert "in transit" in repaired.reply

    # 2. Repeated DB_ERROR on same tool triggers deterministic escalation
    from pydantic import BaseModel

    class DummyInput(BaseModel):
        order_id: str

    def failing_handler(_ctx: ToolContext, _params: DummyInput) -> ToolExecutionResult:
        return ToolExecutionResult(
            tool_name="get_order_status",
            success=False,
            error="DB failure",
            error_code="DB_ERROR",
        )

    from backend.app.tools.support import EscalateToHumanInput, escalate_to_human

    custom_registry = ToolRegistry(
        tools=[
            RegisteredTool(
                name="get_order_status",
                description="Failing stub",
                input_model=DummyInput,
                handler=failing_handler,
            ),
            RegisteredTool(
                name="escalate_to_human",
                description="Escalate",
                input_model=EscalateToHumanInput,
                handler=escalate_to_human,
            ),
        ]
    )
    session_fail = SessionData(session_id="s-dbfail", verified_customer_id="CUST101")
    mock_fail = MockLLMProvider(
        responses=[
            LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1005"})]),
            LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1005"})]),
        ]
    )
    orch_fail = AgentOrchestrator(
        llm_provider=mock_fail,
        tool_registry=custom_registry,
        clock=lambda: FIXED_NOW,
    )
    res_fail = asyncio.run(
        orch_fail.run_turn(session=session_fail, user_text="Where is ORD1005?", db=sqlite_session)
    )
    assert res_fail.escalated is True
    assert res_fail.ticket_id is not None


def test_api_assistant_turn_end_to_end_with_mock_provider():
    engine, factory = _create_seeded_sqlite_factory()
    try:
        mock_llm = MockLLMProvider(
            responses=[
                LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1005"})]),
                LLMResult(content="Your order ORD1005 is currently in transit."),
            ]
        )
        app = create_app(
            settings=AppSettings(llm_provider="mock"),
            session_store=InMemorySessionStore(),
            db_session_factory=factory,
            llm_provider=mock_llm,
        )

        with TestClient(app) as client:
            sess = client.post(
                "/api/sessions",
                json={"customer_id": "CUST101", "phone_last4": "4821", "language_preference": "en"},
            ).json()
            sid = sess["session_id"]

            turn_res = client.post(
                "/api/assistant/turn",
                json={"session_id": sid, "transcript": "Where is ORD1005?"},
            )
            assert turn_res.status_code == 200
            data = turn_res.json()
            assert data["reply"] == "Your order ORD1005 is currently in transit."
            assert data["tools_used"] == ["get_order_status"]
            assert data["active_order_id"] == "ORD1005"

            # Session memory recorded the completed turn
            sess_after = client.get(f"/api/sessions/{sid}").json()
            assert sess_after["history_message_count"] == 2
            assert sess_after["active_order_id"] == "ORD1005"
    finally:
        engine.dispose()
