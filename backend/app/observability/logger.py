from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_API_KEY_RE = re.compile(r"\b(?:gsk_|sk-|hf_)[A-Za-z0-9_-]{8,}\b")
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._-]+", re.IGNORECASE)
_LONG_DIGITS_RE = re.compile(r"\b\d{6,}\b")


def scrub_sensitive_text(text: str | None) -> str:
    """Redact emails, API keys, bearer tokens, and long digit sequences from log strings."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _API_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", cleaned)
    cleaned = _LONG_DIGITS_RE.sub("[REDACTED_NUMBER]", cleaned)
    return cleaned


class StructuredLogger:
    """Thread-safe JSON-lines logger for sessions, tools, RAG, LLM, speech, errors, and escalations."""

    def __init__(
        self,
        *,
        log_file: Path | None = None,
        redact_transcripts: bool = False,
    ) -> None:
        self._log_file = log_file
        self._redact_transcripts = redact_transcripts
        self._lock = threading.Lock()
        self._memory_events: list[dict[str, Any]] = []

    def log_event(
        self,
        event: str,
        *,
        session_id: str | None = None,
        transcript: str | None = None,
        language: str | None = None,
        selected_action: str | None = None,
        tool_name: str | None = None,
        tool_success: bool | None = None,
        tool_duration_ms: float | None = None,
        rag_duration_ms: float | None = None,
        llm_duration_ms: float | None = None,
        speech_duration_ms: float | None = None,
        total_duration_ms: float | None = None,
        error_code: str | None = None,
        escalated: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        if session_id is not None:
            record["session_id"] = session_id
        if transcript is not None:
            record["transcript"] = (
                f"[REDACTED len={len(transcript)}]"
                if self._redact_transcripts
                else scrub_sensitive_text(transcript)[:240]
            )
        if language is not None:
            record["language"] = language
        if selected_action is not None:
            record["selected_action"] = selected_action
        if tool_name is not None:
            record["tool_name"] = tool_name
        if tool_success is not None:
            record["tool_success"] = tool_success
        if tool_duration_ms is not None:
            record["tool_duration_ms"] = round(tool_duration_ms, 2)
        if rag_duration_ms is not None:
            record["rag_duration_ms"] = round(rag_duration_ms, 2)
        if llm_duration_ms is not None:
            record["llm_duration_ms"] = round(llm_duration_ms, 2)
        if speech_duration_ms is not None:
            record["speech_duration_ms"] = round(speech_duration_ms, 2)
        if total_duration_ms is not None:
            record["total_duration_ms"] = round(total_duration_ms, 2)
        if error_code is not None:
            record["error_code"] = error_code
        if escalated is not None:
            record["escalated"] = escalated
        if extra:
            safe_extra = {
                k: (scrub_sensitive_text(v) if isinstance(v, str) else v)
                for k, v in extra.items()
                if "password" not in k.lower() and "api_key" not in k.lower() and "secret" not in k.lower()
            }
            record.update(safe_extra)

        with self._lock:
            self._memory_events.append(record)
            if len(self._memory_events) > 1000:
                self._memory_events = self._memory_events[-1000:]

            if self._log_file is not None:
                self._log_file.parent.mkdir(parents=True, exist_ok=True)
                with self._log_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return record

    def get_recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._memory_events[-max(1, limit):])
