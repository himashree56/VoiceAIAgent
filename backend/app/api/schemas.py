from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.services.session_store import LanguagePreference, SessionData, SupportedLanguage


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    database_configured: bool
    database_reachable: bool
    active_sessions: int


class SessionCreateRequest(BaseModel):
    language_preference: LanguagePreference = "auto"
    customer_id: str | None = Field(default=None, min_length=1, max_length=32)
    phone_last4: str | None = Field(default=None, pattern=r"^\d{4}$")


class SessionVerifyRequest(BaseModel):
    customer_id: str = Field(..., min_length=1, max_length=32)
    phone_last4: str = Field(..., pattern=r"^\d{4}$")


class SessionLanguageUpdateRequest(BaseModel):
    language_preference: LanguagePreference


class SessionResponse(BaseModel):
    session_id: str
    verified_customer_id: str | None
    active_order_id: str | None
    language_preference: LanguagePreference
    detected_language: SupportedLanguage
    history_message_count: int
    escalated: bool
    ticket_id: str | None
    created_at: datetime
    updated_at: datetime
    expires_at: datetime

    @classmethod
    def from_session(cls, session: SessionData) -> SessionResponse:
        return cls(
            session_id=session.session_id,
            verified_customer_id=session.verified_customer_id,
            active_order_id=session.active_order_id,
            language_preference=session.language_preference,
            detected_language=session.detected_language,
            history_message_count=len(session.conversation_history),
            escalated=session.escalated,
            ticket_id=session.ticket_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            expires_at=session.expires_at,
        )


class SessionDeleteResponse(BaseModel):
    session_id: str
    deleted: bool
    persistent_data_retained: bool = True


class CustomerSummary(BaseModel):
    customer_id: str
    name: str
    preferred_language: str


class CustomerListResponse(BaseModel):
    customers: list[CustomerSummary]
    is_demo_verification: bool = True


class ErrorResponse(BaseModel):
    error: str
    code: str


class AssistantTurnRequest(BaseModel):
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    transcript: str = Field(..., min_length=1, max_length=2000)
    language_preference: LanguagePreference | None = None


class AssistantTurnResponse(BaseModel):
    session_id: str
    reply: str
    language: SupportedLanguage = "en"
    language_preference: LanguagePreference = "auto"
    speech_locale: str = "en-IN"
    is_code_switched: bool = False
    tools_used: list[str]
    tool_results: list[dict[str, Any]]
    sources: list[dict[str, Any]] = Field(default_factory=list)
    active_order_id: str | None
    verified_customer_id: str | None
    pending_confirmation: dict[str, Any] | None
    escalated: bool
    ticket_id: str | None
    state_trace: list[str]
    llm_duration_ms: float = 0.0
    total_turn_duration_ms: float = 0.0


class SpeechMetricRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    duration_ms: float = Field(..., ge=0.0, le=300000.0)


class AuthTokenRequest(BaseModel):
    customer_id: str = Field(..., min_length=3, max_length=32)
    phone_last4: str = Field(..., min_length=4, max_length=4, pattern=r"^\d{4}$")


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    customer_id: str
    scope: str


class SpeechTranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    language: LanguagePreference | None = None
    content_type: str = Field(default="audio/wav", max_length=64)


class SpeechTranscribeResponse(BaseModel):
    text: str
    language: str
    duration_ms: float
    provider: str


class SpeechSynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: SupportedLanguage = "en"
