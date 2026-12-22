from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any
import uuid

from pydantic import ValidationError

from backend.app.services.session_store import LanguagePreference, SessionData, SessionStore


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RedisSessionStore(SessionStore):
    """Redis-backed SessionStore implementation with sliding TTL expiration."""

    def __init__(
        self,
        *,
        redis_url: str = "redis://127.0.0.1:6379/0",
        ttl_seconds: int = 1800,
        key_prefix: str = "voxassist:session:",
        redis_client: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._key_prefix = key_prefix
        self._clock = clock or _utc_now
        if redis_client is not None:
            self._client = redis_client
        else:
            import redis  # type: ignore[import-untyped]

            self._client = redis.from_url(redis_url, decode_responses=True)

    def _key(self, session_id: str) -> str:
        return f"{self._key_prefix}{session_id}"

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def create_session(
        self,
        *,
        language_preference: LanguagePreference = "auto",
        verified_customer_id: str | None = None,
    ) -> SessionData:
        now = self._clock()
        session = SessionData(
            session_id=f"sess-{uuid.uuid4().hex[:12]}",
            language_preference=language_preference,
            verified_customer_id=verified_customer_id,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(seconds=self._ttl_seconds),
        )
        self._client.setex(self._key(session.session_id), self._ttl_seconds, session.model_dump_json())
        return session.model_copy(deep=True)

    def get_session(self, session_id: str) -> SessionData | None:
        raw = self._client.get(self._key(session_id))
        if not raw:
            return None
        try:
            session = SessionData.model_validate_json(raw)
        except ValidationError:
            self._client.delete(self._key(session_id))
            return None

        if session.expires_at <= self._clock():
            self._client.delete(self._key(session_id))
            return None
        return session.model_copy(deep=True)

    def save_session(self, session: SessionData) -> SessionData:
        now = self._clock()
        updated = session.model_copy(deep=True)
        updated.updated_at = now
        updated.expires_at = now + timedelta(seconds=self._ttl_seconds)
        self._client.setex(self._key(updated.session_id), self._ttl_seconds, updated.model_dump_json())
        return updated.model_copy(deep=True)

    def delete_session(self, session_id: str) -> bool:
        deleted = self._client.delete(self._key(session_id))
        return bool(deleted)

    def cleanup_expired(self) -> int:
        # Redis handles key expiration automatically via SETEX TTL.
        return 0

    def count_active(self) -> int:
        pattern = f"{self._key_prefix}*"
        return sum(1 for _ in self._client.scan_iter(match=pattern))
