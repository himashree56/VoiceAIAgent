from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import AppSettings
from backend.app.db.base import Base
from backend.app.llm.base import LLMResult, ToolCall
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.main import create_app
from backend.app.observability.logger import StructuredLogger, scrub_sensitive_text
from backend.app.observability.metrics import MetricsCollector
from backend.app.services.session_store import InMemorySessionStore
from backend.eval.run_eval import run_evaluation
from backend.eval.scenarios import build_52_scenarios
from backend.scripts.seed_database import seed_database


def _create_seeded_sqlite_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as s:
        seed_database(s)
    return engine, factory


def test_structured_logger_scrubs_pii_and_secrets(tmp_path: Path):
    log_file = tmp_path / "voxassist.jsonl"
    logger = StructuredLogger(log_file=log_file)

    scrubbed = scrub_sensitive_text(
        "Email me at user@example.com or use Bearer gsk_supersecret12345 and phone 9876543210"
    )
    assert "user@example.com" not in scrubbed
    assert "gsk_supersecret12345" not in scrubbed
    assert "9876543210" not in scrubbed

    entry = logger.log_event(
        "turn_completed",
        session_id="sess-log-1",
        transcript="Contact aarav@example.com key gsk_abcd123456",
        language="en",
        llm_duration_ms=12.345,
        extra={"api_key": "should_be_dropped", "note": "safe"},
    )
    assert "aarav@example.com" not in entry["transcript"]
    assert "gsk_abcd123456" not in entry["transcript"]
    assert "api_key" not in entry
    assert log_file.is_file()


def test_metrics_endpoints_track_turns_tools_and_speech():
    engine, factory = _create_seeded_sqlite_factory()
    try:
        logger = StructuredLogger()
        metrics = MetricsCollector()
        mock_llm = MockLLMProvider(
            responses=[
                LLMResult(tool_calls=[ToolCall(name="get_order_status", arguments={"order_id": "ORD1005"})]),
                LLMResult(content="Order ORD1005 is in transit."),
            ]
        )
        app = create_app(
            settings=AppSettings(llm_provider="mock"),
            session_store=InMemorySessionStore(),
            db_session_factory=factory,
            llm_provider=mock_llm,
            structured_logger=logger,
            metrics=metrics,
        )

        with TestClient(app) as client:
            sess = client.post(
                "/api/sessions",
                json={"customer_id": "CUST101", "phone_last4": "4821"},
            ).json()
            sid = sess["session_id"]

            client.post("/api/assistant/turn", json={"session_id": sid, "transcript": "Where is ORD1005?"})
            speech_res = client.post("/api/metrics/speech", json={"session_id": sid, "duration_ms": 840.5})
            assert speech_res.status_code == 202

            m = client.get("/api/metrics").json()
            assert m["sessions_created"] == 1
            assert m["turns_total"] == 1
            assert m["tool_calls_total"] == 1
            assert m["tool_success_rate"] == 1.0
            assert m["latency"]["speech"]["count"] == 1
            assert m["latency"]["speech"]["p50_ms"] == 840.5
    finally:
        engine.dispose()


def test_52_scenario_evaluation_suite_passes():
    scenarios = build_52_scenarios()
    assert len(scenarios) == 52

    summary = asyncio.run(run_evaluation(scenarios=scenarios))
    assert summary["total_scenarios"] == 52
    assert summary["passed_scenarios"] == 52
    assert summary["task_completion_rate"] == 1.0
    assert summary["tool_selection_accuracy"] == 1.0
    assert summary["escalation_accuracy"] == 1.0
    assert summary["multilingual_accuracy"] == 1.0
