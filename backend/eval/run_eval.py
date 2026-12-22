"""Execute all 52 VoxAssist evaluation scenarios and write measured reports."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from pydantic import BaseModel
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.db.base import Base
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.multilingual.language import normalize_policy_query
from backend.app.observability.metrics import MetricsCollector
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents
from backend.app.rag.retriever import PolicyRetriever
from backend.app.services.session_store import InMemorySessionStore
from backend.app.tools.common import ToolContext, ToolExecutionResult
from backend.app.tools.registry import RegisteredTool, ToolRegistry
from backend.app.tools.support import EscalateToHumanInput, escalate_to_human
from backend.eval.scenarios import EvalScenario, build_52_scenarios
from backend.scripts.seed_database import seed_database


FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
KB_DIR = PROJECT_ROOT / "backend" / "app" / "knowledge_base"


def _create_isolated_db():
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
    with factory() as session:
        seed_database(session, now=FIXED_NOW)
    return engine, factory


def _build_infra_failing_registry() -> ToolRegistry:
    class DummyOrderInput(BaseModel):
        order_id: str

    def fail_db(_ctx: ToolContext, _params: DummyOrderInput) -> ToolExecutionResult:
        return ToolExecutionResult(
            tool_name="get_order_status",
            success=False,
            error="Simulated DB failure",
            error_code="DB_ERROR",
        )

    return ToolRegistry(
        tools=[
            RegisteredTool(
                name="get_order_status",
                description="Failing DB stub",
                input_model=DummyOrderInput,
                handler=fail_db,
            ),
            RegisteredTool(
                name="escalate_to_human",
                description="Escalate",
                input_model=EscalateToHumanInput,
                handler=escalate_to_human,
            ),
        ]
    )


async def run_evaluation(
    *,
    scenarios: list[EvalScenario] | None = None,
    retriever: PolicyRetriever | None = None,
) -> dict[str, Any]:
    """Run all scenarios deterministically and compute measured evaluation metrics."""
    active_scenarios = scenarios or build_52_scenarios()
    if retriever is None:
        docs = load_policy_documents(KB_DIR)
        embedder = SentenceTransformerEmbedder(
            "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
        )
        faiss_index = FaissPolicyIndex.build_from_documents(docs, embedder)
        retriever = PolicyRetriever(
            policy_index=faiss_index,
            min_similarity_threshold=0.30,
            top_k=4,
            query_normalizer=normalize_policy_query,
        )

    metrics = MetricsCollector()
    scenario_outcomes: list[dict[str, Any]] = []

    tool_checks_total = 0
    tool_checks_passed = 0
    rag_checks_total = 0
    rag_checks_passed = 0
    escalation_checks_total = 0
    escalation_checks_passed = 0
    multilingual_total = 0
    multilingual_passed = 0
    answer_checks_total = 0
    answer_checks_passed = 0

    for sc in active_scenarios:
        engine, factory = _create_isolated_db()
        store = InMemorySessionStore()
        session = store.create_session(
            language_preference=sc.language_preference,  # type: ignore[arg-type]
            verified_customer_id=sc.customer_id,
        )
        metrics.record_session_created()

        all_responses = [r for turn in sc.turns for r in turn.llm_responses]
        mock_llm = MockLLMProvider(responses=all_responses)
        registry = _build_infra_failing_registry() if sc.force_infra_failure else ToolRegistry()
        orchestrator = AgentOrchestrator(
            llm_provider=mock_llm,
            tool_registry=registry,
            faq_retriever=retriever.retrieve,
            clock=lambda: FIXED_NOW,
        )

        scenario_passed = True
        failure_reasons: list[str] = []

        try:
            with factory() as db:
                for turn in sc.turns:
                    res = await orchestrator.run_turn(
                        session=session,
                        user_text=turn.transcript,
                        db=db,
                    )
                    metrics.record_turn(
                        total_turn_ms=res.total_turn_duration_ms,
                        llm_duration_ms=res.llm_duration_ms,
                        tool_results=[tr.model_dump() for tr in res.tool_results],
                        escalated=res.escalated,
                    )

                    if turn.expected_tools is not None:
                        tool_checks_total += 1
                        if res.tools_used[: len(turn.expected_tools)] == turn.expected_tools or set(
                            turn.expected_tools
                        ).issubset(set(res.tools_used)):
                            tool_checks_passed += 1
                        else:
                            scenario_passed = False
                            failure_reasons.append(
                                f"Expected tools {turn.expected_tools}, got {res.tools_used}"
                            )

                    if turn.expected_error_codes:
                        actual_codes = {tr.error_code for tr in res.tool_results if tr.error_code}
                        if not set(turn.expected_error_codes).issubset(actual_codes):
                            scenario_passed = False
                            failure_reasons.append(
                                f"Expected error codes {turn.expected_error_codes}, got {actual_codes}"
                            )

                    if turn.expected_reply_contains:
                        answer_checks_total += 1
                        lower_reply = res.reply.lower()
                        if all(sub.lower() in lower_reply for sub in turn.expected_reply_contains):
                            answer_checks_passed += 1
                        else:
                            scenario_passed = False
                            failure_reasons.append(
                                f"Reply missing {turn.expected_reply_contains}: '{res.reply}'"
                            )

                    if turn.expected_escalated is not None:
                        escalation_checks_total += 1
                        if res.escalated == turn.expected_escalated:
                            escalation_checks_passed += 1
                        else:
                            scenario_passed = False
                            failure_reasons.append(
                                f"Expected escalated={turn.expected_escalated}, got {res.escalated}"
                            )

                    if turn.expected_language is not None:
                        multilingual_total += 1
                        if res.language == turn.expected_language:
                            multilingual_passed += 1
                        else:
                            scenario_passed = False
                            failure_reasons.append(
                                f"Expected language={turn.expected_language}, got {res.language}"
                            )

                    if turn.expect_rag_found is not None:
                        rag_checks_total += 1
                        rag_results = [
                            tr for tr in res.tool_results if tr.tool_name == "search_faq"
                        ]
                        if rag_results:
                            found = bool(rag_results[0].data.get("found"))
                            passages = rag_results[0].data.get("passages", [])
                            cat_ok = (
                                True
                                if not turn.expected_rag_category
                                else any(p.get("category") == turn.expected_rag_category for p in passages)
                            )
                            if found == turn.expect_rag_found and (not found or cat_ok):
                                rag_checks_passed += 1
                            else:
                                scenario_passed = False
                                failure_reasons.append(
                                    f"RAG mismatch: found={found}, expected={turn.expect_rag_found}, cat_ok={cat_ok}"
                                )
                        else:
                            scenario_passed = False
                            failure_reasons.append("Expected search_faq call was not made.")
        finally:
            engine.dispose()

        scenario_outcomes.append(
            {
                "id": sc.id,
                "category": sc.category,
                "description": sc.description,
                "passed": scenario_passed,
                "failures": failure_reasons,
            }
        )

    passed_count = sum(1 for o in scenario_outcomes if o["passed"])
    total = len(scenario_outcomes)
    snap = metrics.snapshot()

    summary = {
        "total_scenarios": total,
        "passed_scenarios": passed_count,
        "task_completion_rate": round(passed_count / total, 4) if total else 0.0,
        "tool_selection_accuracy": round(tool_checks_passed / tool_checks_total, 4)
        if tool_checks_total
        else 1.0,
        "tool_execution_success_rate": snap["tool_success_rate"],
        "answer_correctness": round(answer_checks_passed / answer_checks_total, 4)
        if answer_checks_total
        else 1.0,
        "rag_retrieval_relevance": round(rag_checks_passed / rag_checks_total, 4)
        if rag_checks_total
        else 0.0,
        "escalation_accuracy": round(escalation_checks_passed / escalation_checks_total, 4)
        if escalation_checks_total
        else 1.0,
        "multilingual_accuracy": round(multilingual_passed / multilingual_total, 4)
        if multilingual_total
        else 1.0,
        "latency": snap["latency"],
        "by_category": {},
        "outcomes": scenario_outcomes,
    }

    for cat in sorted({o["category"] for o in scenario_outcomes}):
        cat_rows = [o for o in scenario_outcomes if o["category"] == cat]
        cat_pass = sum(1 for o in cat_rows if o["passed"])
        summary["by_category"][cat] = {
            "passed": cat_pass,
            "total": len(cat_rows),
            "rate": round(cat_pass / len(cat_rows), 4),
        }

    return summary


def write_evaluation_reports(summary: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# VoxAssist 52-Scenario Evaluation Report",
        "",
        "*(Measured under deterministic `MockLLMProvider` + real `ToolRegistry` + real FAISS `all-MiniLM-L6-v2` + seeded SQLAlchemy DB)*",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Measured Result |",
        "| --- | --- |",
        f"| Scenarios Passed | {summary['passed_scenarios']}/{summary['total_scenarios']} ({summary['task_completion_rate']:.1%}) |",
        f"| Tool Selection Accuracy | {summary['tool_selection_accuracy']:.1%} |",
        f"| Answer Correctness | {summary['answer_correctness']:.1%} |",
        f"| RAG Retrieval Relevance | {summary['rag_retrieval_relevance']:.1%} |",
        f"| Escalation Accuracy | {summary['escalation_accuracy']:.1%} |",
        f"| Multilingual Detection Accuracy | {summary['multilingual_accuracy']:.1%} |",
        f"| End-to-End Turn Latency (p50 / p95) | {summary['latency']['turn']['p50_ms']} ms / {summary['latency']['turn']['p95_ms']} ms |",
        f"| RAG Search Latency (p50 / p95) | {summary['latency']['rag']['p50_ms']} ms / {summary['latency']['rag']['p95_ms']} ms |",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Rate |",
        "| --- | --- | --- |",
    ]
    for cat, stats in summary["by_category"].items():
        lines.append(f"| `{cat}` | {stats['passed']}/{stats['total']} | {stats['rate']:.1%} |")

    failures = [o for o in summary["outcomes"] if not o["passed"]]
    if failures:
        lines.extend(["", "## Failures", ""])
        for f in failures:
            lines.append(f"- **{f['id']}**: {'; '.join(f['failures'])}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path


if __name__ == "__main__":
    result = asyncio.run(run_evaluation())
    md_file, json_file = write_evaluation_reports(result, Path(__file__).resolve().parent)
    print(
        f"Evaluation complete: {result['passed_scenarios']}/{result['total_scenarios']} passed "
        f"(RAG={result['rag_retrieval_relevance']:.0%}, p50={result['latency']['turn']['p50_ms']}ms). "
        f"Saved to {md_file}"
    )
