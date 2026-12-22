from __future__ import annotations

import base64
import json

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.agent.orchestrator import AgentOrchestrator, AgentTurnResult
from backend.app.api.schemas import (
    AssistantTurnRequest,
    AssistantTurnResponse,
    AuthTokenRequest,
    AuthTokenResponse,
    CustomerListResponse,
    CustomerSummary,
    HealthResponse,
    SessionCreateRequest,
    SessionDeleteResponse,
    SessionLanguageUpdateRequest,
    SessionResponse,
    SessionVerifyRequest,
    SpeechMetricRequest,
    SpeechSynthesizeRequest,
    SpeechTranscribeRequest,
    SpeechTranscribeResponse,
)
from backend.app.core.auth import AuthError, TokenClaims, decode_access_token, issue_access_token
from backend.app.core.config import AppSettings
from backend.app.core.rate_limit import SlidingWindowRateLimiter
from backend.app.db.models import Customer
from backend.app.llm.base import LLMProviderError
from backend.app.observability.logger import StructuredLogger
from backend.app.observability.metrics import MetricsCollector
from backend.app.services.session_store import SessionData, SessionStore
from backend.app.speech.base import SpeechProviderError, SpeechToTextProvider, TextToSpeechProvider

router = APIRouter(prefix="/api", tags=["voxassist"])


def get_settings(request: Request) -> AppSettings:
    return request.app.state.settings


def get_session_store(request: Request) -> SessionStore:
    return request.app.state.session_store


def get_db_factory(request: Request) -> sessionmaker[Session] | None:
    return request.app.state.db_session_factory


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return request.app.state.rate_limiter


def get_orchestrator(request: Request) -> AgentOrchestrator:
    return request.app.state.orchestrator


def get_logger(request: Request) -> StructuredLogger:
    return request.app.state.structured_logger


def get_metrics(request: Request) -> MetricsCollector:
    return request.app.state.metrics


def get_stt_provider(request: Request) -> SpeechToTextProvider:
    return request.app.state.stt_provider


def get_tts_provider(request: Request) -> TextToSpeechProvider:
    return request.app.state.tts_provider


def resolve_bearer_claims(
    authorization: str | None = Header(default=None),
    settings: AppSettings = Depends(get_settings),
) -> TokenClaims | None:
    if not authorization:
        if settings.require_oauth_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error": "Bearer token required.", "code": "MISSING_TOKEN"},
            )
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "Invalid Authorization header scheme.", "code": "INVALID_TOKEN"},
        )
    try:
        return decode_access_token(token, settings)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": str(exc), "code": exc.code},
        ) from exc


def enforce_rate_limit(
    request: Request,
    response: Response,
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> None:
    client_host = request.client.host if request.client else "unknown"
    session_header = request.headers.get("X-Session-ID", "").strip()
    rate_key = f"{client_host}:{session_header}" if session_header else client_host

    allowed, retry_after = limiter.check_allowed(rate_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "Rate limit exceeded. Please wait before retrying.",
                "code": "RATE_LIMIT_EXCEEDED",
            },
            headers={"Retry-After": str(retry_after)},
        )


def _check_database_reachable(db_factory: sessionmaker[Session] | None) -> bool:
    if db_factory is None:
        return False
    try:
        with db_factory() as db:
            db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _verify_demo_customer(
    db_factory: sessionmaker[Session] | None,
    customer_id: str,
    phone_last4: str,
) -> Customer:
    if db_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database is not available.", "code": "DATABASE_UNAVAILABLE"},
        )

    cleaned_id = customer_id.strip().upper()
    try:
        with db_factory() as db:
            customer = db.get(Customer, cleaned_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database is temporarily unavailable.", "code": "DATABASE_UNAVAILABLE"},
        ) from exc

    if customer is None or customer.phone_last4 != phone_last4:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "Invalid customer verification details.",
                "code": "VERIFICATION_FAILED",
            },
        )
    return customer


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: AppSettings = Depends(get_settings),
    store: SessionStore = Depends(get_session_store),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
) -> HealthResponse:
    db_configured = bool(settings.database_url) or db_factory is not None
    db_reachable = _check_database_reachable(db_factory)
    overall_status = "ok" if (not db_configured or db_reachable) else "degraded"

    return HealthResponse(
        status=overall_status,
        app_name=settings.app_name,
        environment=settings.app_env,
        database_configured=db_configured,
        database_reachable=db_reachable,
        active_sessions=store.count_active(),
    )


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
def create_session(
    payload: SessionCreateRequest | None = None,
    store: SessionStore = Depends(get_session_store),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
    logger: StructuredLogger = Depends(get_logger),
    metrics: MetricsCollector = Depends(get_metrics),
) -> SessionResponse:
    req = payload or SessionCreateRequest()

    verified_customer_id: str | None = None
    if req.customer_id is not None or req.phone_last4 is not None:
        if not req.customer_id or not req.phone_last4:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "Both customer_id and phone_last4 are required for demo verification.",
                    "code": "VERIFICATION_REQUIRED",
                },
            )
        customer = _verify_demo_customer(db_factory, req.customer_id, req.phone_last4)
        verified_customer_id = customer.customer_id

    session = store.create_session(
        language_preference=req.language_preference,
        verified_customer_id=verified_customer_id,
    )
    metrics.record_session_created()
    logger.log_event(
        "session_created",
        session_id=session.session_id,
        language=session.detected_language,
    )
    return SessionResponse.from_session(session)


@router.get(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def get_session(
    session_id: str,
    store: SessionStore = Depends(get_session_store),
) -> SessionResponse:
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "Session not found or expired.", "code": "SESSION_NOT_FOUND"},
        )
    return SessionResponse.from_session(session)


@router.post(
    "/sessions/{session_id}/verify",
    response_model=SessionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def verify_session_customer(
    session_id: str,
    payload: SessionVerifyRequest,
    store: SessionStore = Depends(get_session_store),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
) -> SessionResponse:
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "Session not found or expired.", "code": "SESSION_NOT_FOUND"},
        )

    customer = _verify_demo_customer(db_factory, payload.customer_id, payload.phone_last4)
    session.verified_customer_id = customer.customer_id
    if customer.preferred_language in ("en", "hi", "te"):
        session.detected_language = customer.preferred_language  # type: ignore[assignment]
    saved = store.save_session(session)
    return SessionResponse.from_session(saved)


@router.patch(
    "/sessions/{session_id}/language",
    response_model=SessionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def update_session_language(
    session_id: str,
    payload: SessionLanguageUpdateRequest,
    store: SessionStore = Depends(get_session_store),
) -> SessionResponse:
    """Update active language preference mid-session while preserving conversation context."""
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "Session not found or expired.", "code": "SESSION_NOT_FOUND"},
        )

    session.language_preference = payload.language_preference
    if payload.language_preference in ("en", "hi", "te"):
        session.detected_language = payload.language_preference  # type: ignore[assignment]
    saved = store.save_session(session)
    return SessionResponse.from_session(saved)


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionDeleteResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def delete_session(
    session_id: str,
    store: SessionStore = Depends(get_session_store),
) -> SessionDeleteResponse:
    """Reset ephemeral session memory only; persistent DB business records remain intact."""
    deleted = store.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "Session not found or already expired.", "code": "SESSION_NOT_FOUND"},
        )
    return SessionDeleteResponse(session_id=session_id, deleted=True, persistent_data_retained=True)


@router.get(
    "/customers",
    response_model=CustomerListResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def list_demo_customers(
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
) -> CustomerListResponse:
    """Return non-PII summary of synthetic demo customers for UI selector."""
    if db_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database is not available.", "code": "DATABASE_UNAVAILABLE"},
        )

    try:
        with db_factory() as db:
            rows = db.execute(
                select(Customer.customer_id, Customer.name, Customer.preferred_language).order_by(
                    Customer.customer_id
                )
            ).all()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database is temporarily unavailable.", "code": "DATABASE_UNAVAILABLE"},
        ) from exc

    return CustomerListResponse(
        customers=[
            CustomerSummary(
                customer_id=row.customer_id,
                name=row.name,
                preferred_language=row.preferred_language,
            )
            for row in rows
        ],
        is_demo_verification=True,
    )


def _prepare_turn_session(
    payload: AssistantTurnRequest,
    store: SessionStore,
    db_factory: sessionmaker[Session] | None,
    metrics: MetricsCollector,
    claims: TokenClaims | None,
) -> tuple[str, SessionData]:
    cleaned_transcript = payload.transcript.strip()
    if not cleaned_transcript:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Transcript cannot be empty.", "code": "EMPTY_INPUT"},
        )

    if db_factory is None:
        metrics.record_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database is not available.", "code": "DATABASE_UNAVAILABLE"},
        )

    if payload.session_id is not None:
        session = store.get_session(payload.session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "Session not found or expired.", "code": "SESSION_NOT_FOUND"},
            )
    else:
        session = store.create_session(
            language_preference=payload.language_preference or "auto",
            verified_customer_id=claims.sub if claims else None,
        )
        metrics.record_session_created()

    if claims is not None:
        if session.verified_customer_id and session.verified_customer_id != claims.sub:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "Bearer token does not match the verified session customer.",
                    "code": "CUSTOMER_MISMATCH",
                },
            )
        session.verified_customer_id = claims.sub

    if payload.language_preference is not None:
        session.language_preference = payload.language_preference
        if payload.language_preference in ("en", "hi", "te"):
            session.detected_language = payload.language_preference  # type: ignore[assignment]

    return cleaned_transcript, session


def _finalize_turn_result(
    *,
    session: SessionData,
    cleaned_transcript: str,
    result: AgentTurnResult,
    store: SessionStore,
    logger: StructuredLogger,
    metrics: MetricsCollector,
) -> AssistantTurnResponse:
    store.save_session(session)

    serialized_tools = [tr.model_dump() for tr in result.tool_results]
    metrics.record_turn(
        total_turn_ms=result.total_turn_duration_ms,
        llm_duration_ms=result.llm_duration_ms,
        tool_results=serialized_tools,
        escalated=result.escalated,
    )
    rag_ms = sum(
        tr.duration_ms for tr in result.tool_results if tr.tool_name == "search_faq"
    )
    tool_ms = sum(
        tr.duration_ms for tr in result.tool_results if tr.tool_name != "search_faq"
    )
    logger.log_event(
        "escalation_triggered" if result.escalated else "turn_completed",
        session_id=session.session_id,
        transcript=cleaned_transcript,
        language=result.language,
        selected_action=",".join(result.tools_used) if result.tools_used else "direct_reply",
        tool_duration_ms=tool_ms if tool_ms > 0 else None,
        rag_duration_ms=rag_ms if rag_ms > 0 else None,
        llm_duration_ms=result.llm_duration_ms,
        total_duration_ms=result.total_turn_duration_ms,
        escalated=result.escalated,
        extra={"ticket_id": result.ticket_id} if result.ticket_id else None,
    )

    return AssistantTurnResponse(
        session_id=session.session_id,
        reply=result.reply,
        language=result.language,
        language_preference=result.language_preference,
        speech_locale=result.speech_locale,
        is_code_switched=result.is_code_switched,
        tools_used=result.tools_used,
        tool_results=serialized_tools,
        sources=result.sources,
        active_order_id=result.active_order_id,
        verified_customer_id=result.verified_customer_id,
        pending_confirmation=result.pending_confirmation,
        escalated=result.escalated,
        ticket_id=result.ticket_id,
        state_trace=result.state_trace,
        llm_duration_ms=result.llm_duration_ms,
        total_turn_duration_ms=result.total_turn_duration_ms,
    )


@router.post("/auth/token", response_model=AuthTokenResponse)
def issue_customer_token(
    payload: AuthTokenRequest,
    settings: AppSettings = Depends(get_settings),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
) -> AuthTokenResponse:
    """Issue a signed HS256 OAuth-style Bearer token after verifying customer credentials."""
    customer = _verify_demo_customer(db_factory, payload.customer_id, payload.phone_last4)
    token_data = issue_access_token(customer_id=customer.customer_id, settings=settings)
    return AuthTokenResponse(**token_data)


@router.post(
    "/assistant/turn",
    response_model=AssistantTurnResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def assistant_turn(
    payload: AssistantTurnRequest,
    store: SessionStore = Depends(get_session_store),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
    logger: StructuredLogger = Depends(get_logger),
    metrics: MetricsCollector = Depends(get_metrics),
    claims: TokenClaims | None = Depends(resolve_bearer_claims),
) -> AssistantTurnResponse:
    """Process one customer turn through the agent orchestrator and return a structured JSON reply."""
    cleaned_transcript, session = _prepare_turn_session(
        payload, store, db_factory, metrics, claims
    )
    assert db_factory is not None

    try:
        with db_factory() as db:
            result = await orchestrator.run_turn(
                session=session,
                user_text=cleaned_transcript,
                db=db,
            )
    except LLMProviderError as exc:
        metrics.record_error()
        logger.log_event(
            "error",
            session_id=session.session_id,
            transcript=cleaned_transcript,
            error_code=exc.code,
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": str(exc), "code": exc.code},
        ) from exc

    return _finalize_turn_result(
        session=session,
        cleaned_transcript=cleaned_transcript,
        result=result,
        store=store,
        logger=logger,
        metrics=metrics,
    )


@router.post(
    "/assistant/turn/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
async def assistant_turn_stream(
    payload: AssistantTurnRequest,
    store: SessionStore = Depends(get_session_store),
    db_factory: sessionmaker[Session] | None = Depends(get_db_factory),
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
    logger: StructuredLogger = Depends(get_logger),
    metrics: MetricsCollector = Depends(get_metrics),
    claims: TokenClaims | None = Depends(resolve_bearer_claims),
) -> StreamingResponse:
    """Stream SSE events (state, tool_call, tool_result, token, speech_chunk, final) for low time-to-first-audio."""
    cleaned_transcript, session = _prepare_turn_session(
        payload, store, db_factory, metrics, claims
    )
    assert db_factory is not None

    async def event_generator():
        try:
            with db_factory() as db:
                async for ev in orchestrator.stream_turn(
                    session=session,
                    user_text=cleaned_transcript,
                    db=db,
                ):
                    if ev["type"] == "final":
                        final_resp = _finalize_turn_result(
                            session=session,
                            cleaned_transcript=cleaned_transcript,
                            result=ev["result"],
                            store=store,
                            logger=logger,
                            metrics=metrics,
                        )
                        frame = {"type": "final", "turn": final_resp.model_dump(mode="json")}
                    else:
                        frame = ev
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
        except LLMProviderError as exc:
            metrics.record_error()
            logger.log_event(
                "error",
                session_id=session.session_id,
                transcript=cleaned_transcript,
                error_code=exc.code,
            )
            err_frame = {"type": "error", "error": str(exc), "code": exc.code, "status": exc.status_code}
            yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/speech/transcribe",
    response_model=SpeechTranscribeResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def transcribe_speech(
    payload: SpeechTranscribeRequest,
    stt_provider: SpeechToTextProvider = Depends(get_stt_provider),
) -> SpeechTranscribeResponse:
    """Transcribe base64-encoded audio locally using the configured STT provider (e.g. faster-whisper)."""
    try:
        audio_bytes = base64.b64decode(payload.audio_base64, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid base64 audio payload.", "code": "INVALID_AUDIO_BASE64"},
        ) from exc

    try:
        res = await stt_provider.transcribe(
            audio_bytes,
            language=payload.language,
            content_type=payload.content_type,
        )
    except SpeechProviderError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": str(exc), "code": exc.code},
        ) from exc

    return SpeechTranscribeResponse(
        text=res.text,
        language=res.language,
        duration_ms=res.duration_ms,
        provider=res.provider,
    )


@router.post(
    "/speech/synthesize/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
async def synthesize_speech_stream(
    payload: SpeechSynthesizeRequest,
    tts_provider: TextToSpeechProvider = Depends(get_tts_provider),
) -> StreamingResponse:
    """Stream incremental spoken sentence chunks (with optional WAV audio bytes) as SSE."""
    async def event_generator():
        try:
            async for chunk in tts_provider.stream_synthesize(payload.text, language=payload.language):
                frame = {
                    "type": "tts_chunk",
                    "index": chunk.index,
                    "text": chunk.text,
                    "content_type": chunk.content_type,
                    "is_final": chunk.is_final,
                    "audio_base64": base64.b64encode(chunk.audio_bytes).decode("ascii")
                    if chunk.audio_bytes
                    else None,
                }
                yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
        except SpeechProviderError as exc:
            err_frame = {"type": "error", "error": str(exc), "code": exc.code}
            yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/metrics")
def get_performance_metrics(metrics: MetricsCollector = Depends(get_metrics)) -> dict:
    """Return local aggregated performance and tool/RAG/escalation metrics."""
    return metrics.snapshot()


@router.post("/metrics/speech", status_code=status.HTTP_202_ACCEPTED)
def record_speech_metric(
    payload: SpeechMetricRequest,
    logger: StructuredLogger = Depends(get_logger),
    metrics: MetricsCollector = Depends(get_metrics),
) -> dict[str, str]:
    """Record browser TTS/speech playback latency reported by the frontend."""
    metrics.record_speech_duration(payload.duration_ms)
    logger.log_event(
        "speech_reported",
        session_id=payload.session_id,
        speech_duration_ms=payload.duration_ms,
    )
    return {"status": "recorded"}
