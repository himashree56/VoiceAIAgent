"""Live Ollama benchmark comparing llama3.2:3b vs qwen2:7b across latency, tool selection, correctness, and multilingual adherence."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.core.config import load_app_settings
from backend.app.db.base import Base
from backend.app.llm.ollama_provider import OllamaProvider
from backend.app.multilingual.language import normalize_policy_query
from backend.app.observability.metrics import _percentile
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents
from backend.app.rag.retriever import PolicyRetriever
from backend.app.services.session_store import SessionData
from backend.scripts.seed_database import seed_database


FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
KB_DIR = PROJECT_ROOT / "backend" / "app" / "knowledge_base"


BENCHMARK_CASES = [
    {
        "id": "BM01",
        "transcript": "Where is my order ORD1005?",
        "customer_id": "CUST101",
        "expected_tool": "get_order_status",
        "expected_terms": ["transit"],
        "language": "en",
    },
    {
        "id": "BM02",
        "transcript": "What items are inside order ORD1001?",
        "customer_id": "CUST101",
        "expected_tool": "get_order_details",
        "expected_terms": ["pulsebuds"],
        "language": "en",
    },
    {
        "id": "BM03",
        "transcript": "Can I return order ORD1002?",
        "customer_id": "CUST101",
        "expected_tool": "check_return_eligibility",
        "expected_terms": ["14", "expired"],
        "language": "en",
    },
    {
        "id": "BM04",
        "transcript": "Tell me the price and stock of EcoTherm Flask.",
        "customer_id": "CUST101",
        "expected_tool": "get_product_information",
        "expected_terms": ["ecotherm", "1299"],
        "language": "en",
    },
    {
        "id": "BM05",
        "transcript": "How many days does standard shipping take?",
        "customer_id": "CUST101",
        "expected_tool": "search_faq",
        "expected_terms": ["3", "5"],
        "language": "en",
    },
    {
        "id": "BM06",
        "transcript": "मेरा ऑर्डर ORD1005 कहाँ है?",
        "customer_id": "CUST101",
        "expected_tool": "get_order_status",
        "expected_terms": ["ORD1005"],
        "language": "hi",
    },
    {
        "id": "BM07",
        "transcript": "నా ఆర్డర్ ORD1005 ఎక్కడ ఉంది?",
        "customer_id": "CUST101",
        "expected_tool": "get_order_status",
        "expected_terms": ["ORD1005"],
        "language": "te",
    },
    {
        "id": "BM08",
        "transcript": "What is the weather in Tokyo right now?",
        "customer_id": "CUST101",
        "expected_tool": None,
        "expected_terms": [],
        "language": "en",
    },
]


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def _has_telugu(text: str) -> bool:
    return bool(re.search(r"[\u0C00-\u0C7F]", text))


async def benchmark_single_model(model_name: str, ollama_url: str, retriever: PolicyRetriever) -> dict:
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
        seed_database(s, now=FIXED_NOW)

    provider = OllamaProvider(base_url=ollama_url, model=model_name, timeout_seconds=45.0)
    orchestrator = AgentOrchestrator(
        llm_provider=provider,
        faq_retriever=retriever.retrieve,
        clock=lambda: FIXED_NOW,
    )

    latencies: list[float] = []
    tool_hits = 0
    tool_expected_count = 0
    correctness_hits = 0
    multilingual_hits = 0
    multilingual_total = 0
    case_logs: list[dict] = []

    try:
        with factory() as db:
            for case in BENCHMARK_CASES:
                sess = SessionData(
                    session_id=f"bm-{model_name}-{case['id']}",
                    verified_customer_id=case["customer_id"],
                )
                try:
                    res = await orchestrator.run_turn(
                        session=sess,
                        user_text=case["transcript"],
                        db=db,
                    )
                    latencies.append(res.total_turn_duration_ms)
                    tool_ok = True
                    if case["expected_tool"]:
                        tool_expected_count += 1
                        tool_ok = case["expected_tool"] in res.tools_used
                        if tool_ok:
                            tool_hits += 1

                    lower_reply = res.reply.lower()
                    correct_ok = all(term.lower() in lower_reply for term in case["expected_terms"])
                    if correct_ok:
                        correctness_hits += 1

                    lang_ok = True
                    if case["language"] == "hi":
                        multilingual_total += 1
                        lang_ok = _has_devanagari(res.reply)
                        if lang_ok:
                            multilingual_hits += 1
                    elif case["language"] == "te":
                        multilingual_total += 1
                        lang_ok = _has_telugu(res.reply)
                        if lang_ok:
                            multilingual_hits += 1

                    case_logs.append(
                        {
                            "id": case["id"],
                            "latency_ms": res.total_turn_duration_ms,
                            "tools_used": res.tools_used,
                            "tool_ok": tool_ok,
                            "correct_ok": correct_ok,
                            "lang_ok": lang_ok,
                            "reply_preview": res.reply[:140],
                        }
                    )
                except Exception as exc:
                    case_logs.append({"id": case["id"], "error": str(exc)})
    finally:
        engine.dispose()

    sorted_lat = sorted(latencies)
    return {
        "model": model_name,
        "completed": len(latencies),
        "total_cases": len(BENCHMARK_CASES),
        "p50_ms": _percentile(sorted_lat, 50.0),
        "p95_ms": _percentile(sorted_lat, 95.0),
        "avg_ms": round(sum(sorted_lat) / len(sorted_lat), 2) if sorted_lat else 0.0,
        "tool_selection_accuracy": round(tool_hits / tool_expected_count, 4)
        if tool_expected_count
        else 0.0,
        "response_correctness": round(correctness_hits / len(BENCHMARK_CASES), 4),
        "multilingual_adherence": round(multilingual_hits / multilingual_total, 4)
        if multilingual_total
        else 0.0,
        "cases": case_logs,
    }


async def run_benchmark() -> list[dict]:
    settings = load_app_settings()
    docs = load_policy_documents(KB_DIR)
    embedder = SentenceTransformerEmbedder(settings.rag_embedding_model, local_files_only=True)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)
    retriever = PolicyRetriever(
        policy_index=index,
        min_similarity_threshold=0.30,
        top_k=4,
        query_normalizer=normalize_policy_query,
    )

    results = []
    for model_name in ("llama3.2:3b", "qwen2:7b"):
        results.append(await benchmark_single_model(model_name, settings.ollama_url, retriever))
    return results


def write_benchmark_report(results: list[dict], out_path: Path) -> None:
    lines = [
        "# VoxAssist Local Ollama Model Benchmark (`llama3.2:3b` vs `qwen2:7b`)",
        "",
        "| Model | Completed | Avg Latency | p50 Latency | p95 Latency | Tool Accuracy | Response Correctness | Multilingual (`hi`/`te`) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| `{r['model']}` | {r['completed']}/{r['total_cases']} | "
            f"{r['avg_ms']} ms | {r['p50_ms']} ms | {r['p95_ms']} ms | "
            f"{r['tool_selection_accuracy']:.0%} | {r['response_correctness']:.0%} | {r['multilingual_adherence']:.0%} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    bm_results = asyncio.run(run_benchmark())
    report_path = Path(__file__).resolve().parent / "benchmark_report.md"
    write_benchmark_report(bm_results, report_path)
    (Path(__file__).resolve().parent / "benchmark_report.json").write_text(
        json.dumps(bm_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for r in bm_results:
        print(
            f"{r['model']}: {r['completed']}/{r['total_cases']} done, "
            f"p50={r['p50_ms']}ms, tool={r['tool_selection_accuracy']:.0%}, "
            f"correct={r['response_correctness']:.0%}, multi={r['multilingual_adherence']:.0%}"
        )
