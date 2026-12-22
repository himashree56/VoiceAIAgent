from __future__ import annotations

import math
import threading
from typing import Any


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return round(sorted_values[low], 2)
    frac = rank - low
    val = sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac
    return round(val, 2)


def _summarize_latencies(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "avg_ms": round(sum(ordered) / len(ordered), 2),
        "p50_ms": _percentile(ordered, 50.0),
        "p95_ms": _percentile(ordered, 95.0),
        "max_ms": round(ordered[-1], 2),
    }


class MetricsCollector:
    """Thread-safe in-memory performance and outcome metrics aggregator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions_created = 0
        self._turns_total = 0
        self._escalations_total = 0
        self._errors_total = 0
        self._tool_calls_total = 0
        self._tool_calls_succeeded = 0
        self._rag_queries_total = 0
        self._rag_queries_found = 0
        self._llm_latencies_ms: list[float] = []
        self._tool_latencies_ms: list[float] = []
        self._rag_latencies_ms: list[float] = []
        self._speech_latencies_ms: list[float] = []
        self._turn_latencies_ms: list[float] = []

    def record_session_created(self) -> None:
        with self._lock:
            self._sessions_created += 1

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def record_speech_duration(self, duration_ms: float) -> None:
        if duration_ms < 0:
            return
        with self._lock:
            self._speech_latencies_ms.append(float(duration_ms))

    def record_turn(
        self,
        *,
        total_turn_ms: float,
        llm_duration_ms: float,
        tool_results: list[dict[str, Any]],
        escalated: bool,
    ) -> None:
        with self._lock:
            self._turns_total += 1
            self._turn_latencies_ms.append(float(total_turn_ms))
            if llm_duration_ms > 0:
                self._llm_latencies_ms.append(float(llm_duration_ms))
            if escalated:
                self._escalations_total += 1

            for tr in tool_results:
                self._tool_calls_total += 1
                if tr.get("success"):
                    self._tool_calls_succeeded += 1
                dur = float(tr.get("duration_ms") or 0.0)
                if tr.get("tool_name") == "search_faq":
                    self._rag_queries_total += 1
                    self._rag_latencies_ms.append(dur)
                    if tr.get("data", {}).get("found"):
                        self._rag_queries_found += 1
                else:
                    self._tool_latencies_ms.append(dur)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            tool_success_rate = (
                round(self._tool_calls_succeeded / self._tool_calls_total, 4)
                if self._tool_calls_total
                else 1.0
            )
            rag_hit_rate = (
                round(self._rag_queries_found / self._rag_queries_total, 4)
                if self._rag_queries_total
                else 0.0
            )
            return {
                "sessions_created": self._sessions_created,
                "turns_total": self._turns_total,
                "escalations_total": self._escalations_total,
                "errors_total": self._errors_total,
                "tool_calls_total": self._tool_calls_total,
                "tool_calls_succeeded": self._tool_calls_succeeded,
                "tool_success_rate": tool_success_rate,
                "rag_queries_total": self._rag_queries_total,
                "rag_queries_found": self._rag_queries_found,
                "rag_hit_rate": rag_hit_rate,
                "latency": {
                    "turn": _summarize_latencies(self._turn_latencies_ms),
                    "llm": _summarize_latencies(self._llm_latencies_ms),
                    "tool": _summarize_latencies(self._tool_latencies_ms),
                    "rag": _summarize_latencies(self._rag_latencies_ms),
                    "speech": _summarize_latencies(self._speech_latencies_ms),
                },
            }
