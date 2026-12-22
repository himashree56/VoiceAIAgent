from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import threading
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field

LanguagePreference = Literal["auto", "en", "hi", "te"]
SupportedLanguage = Literal["en", "hi", "te"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SessionMessage(BaseModel):
    """Single conversational turn entry stored in session memory."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)
    timestamp: datetime = Field(default_factory=_utc_now)


class SessionData(BaseModel):
    """Isolated per-session conversational and customer context."""

    session_id: str
    verified_customer_id: str | None = None
    active_order_id: str | None = None
    language_preference: LanguagePreference = "auto"
    detected_language: SupportedLanguage = "en"
    conversation_history: list[SessionMessage] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    escalated: bool = False
    ticket_id: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    expires_at: datetime = Field(default_factory=lambda: _utc_now() + timedelta(seconds=1800))

    def append_turn(self, user_text: str, assistant_text: str) -> None:
        """Append a completed user/assistant turn to session history."""
        cleaned_user = user_text.strip()
        cleaned_assistant = assistant_text.strip()
        if cleaned_user:
            self.conversation_history.append(SessionMessage(role="user", content=cleaned_user))
        if cleaned_assistant:
            self.conversation_history.append(
                SessionMessage(role="assistant", content=cleaned_assistant)
            )

    def get_recent_history(self, max_turns: int = 8) -> list[SessionMessage]:
        """Return at most the most recent `max_turns` user/assistant turn pairs."""
        if max_turns <= 0:
            return []
        max_messages = max_turns * 2
        return list(self.conversation_history[-max_messages:])


class SessionStore(ABC):
    """Abstract session storage interface enabling pluggable InMemory, Redis, or Postgres stores."""

    @abstractmethod
    def create_session(
        self,
        *,
        language_preference: LanguagePreference = "auto",
        verified_customer_id: str | None = None,
    ) -> SessionData:
        """Create and persist a new isolated session."""

    @abstractmethod
    def get_session(self, session_id: str) -> SessionData | None:
        """Return a session by ID if it exists and has not expired."""

    @abstractmethod
    def save_session(self, session: SessionData) -> SessionData:
        """Persist updated session state and refresh its sliding expiration window."""

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        """Delete a session's ephemeral memory without touching persistent business records."""

    @abstractmethod
    def cleanup_expired(self) -> int:
        """Remove expired sessions and return the count removed."""

    @abstractmethod
    def count_active(self) -> int:
        """Return the number of non-expired active sessions."""


class InMemorySessionStore(SessionStore):
    """Thread-safe in-memory SessionStore implementation with TTL eviction and deep-copy isolation."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()

    def _is_expired(self, session: SessionData, now: datetime) -> bool:
        return session.expires_at <= now

    def create_session(
        self,
        *,
        language_preference: LanguagePreference = "auto",
        verified_customer_id: str | None = None,
    ) -> SessionData:
        now = self._clock()
        session = SessionData(
            session_id=uuid.uuid4().hex,
            verified_customer_id=verified_customer_id,
            language_preference=language_preference,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(seconds=self._ttl_seconds),
        )
        with self._lock:
            self._sessions[session.session_id] = session.model_copy(deep=True)
        return session.model_copy(deep=True)

    def get_session(self, session_id: str) -> SessionData | None:
        now = self._clock()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if self._is_expired(session, now):
                self._sessions.pop(session_id, None)
                return None
            return session.model_copy(deep=True)

    def save_session(self, session: SessionData) -> SessionData:
        now = self._clock()
        with self._lock:
            existing = self._sessions.get(session.session_id)
            if existing is None or self._is_expired(existing, now):
                self._sessions.pop(session.session_id, None)
                raise KeyError(f"Session '{session.session_id}' does not exist or has expired.")

            updated = session.model_copy(deep=True)
            updated.updated_at = now
            updated.expires_at = now + timedelta(seconds=self._ttl_seconds)
            self._sessions[session.session_id] = updated
            return updated.model_copy(deep=True)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def cleanup_expired(self) -> int:
        now = self._clock()
        with self._lock:
            expired_ids = [
                sid for sid, sess in self._sessions.items() if self._is_expired(sess, now)
            ]
            for sid in expired_ids:
                self._sessions.pop(sid, None)
            return len(expired_ids)

    def count_active(self) -> int:
        now = self._clock()
        with self._lock:
            expired_ids = [
                sid for sid, sess in self._sessions.items() if self._is_expired(sess, now)
            ]
            for sid in expired_ids:
                self._sessions.pop(sid, None)
            return len(self._sessions)
