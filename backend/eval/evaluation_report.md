# VoxAssist 52-Scenario Evaluation Report

*(Measured under deterministic `MockLLMProvider` + real `ToolRegistry` + real FAISS `all-MiniLM-L6-v2` + seeded SQLAlchemy DB)*

## Overall Metrics

| Metric | Measured Result |
| --- | --- |
| Scenarios Passed | 52/52 (100.0%) |
| Tool Selection Accuracy | 100.0% |
| Answer Correctness | 100.0% |
| RAG Retrieval Relevance | 100.0% |
| Escalation Accuracy | 100.0% |
| Multilingual Detection Accuracy | 100.0% |
| End-to-End Turn Latency (p50 / p95) | 6.94 ms / 52.27 ms |
| RAG Search Latency (p50 / p95) | 35.34 ms / 90.17 ms |

## Category Breakdown

| Category | Passed | Rate |
| --- | --- | --- |
| `agent_behavior` | 8/8 | 100.0% |
| `multilingual` | 8/8 | 100.0% |
| `order_tracking` | 9/9 | 100.0% |
| `rag_and_hallucination` | 9/9 | 100.0% |
| `returns_and_cancellations` | 10/10 | 100.0% |
| `voice_and_api` | 8/8 | 100.0% |
