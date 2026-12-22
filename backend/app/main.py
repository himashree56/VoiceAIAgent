from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session, sessionmaker

from backend.app.agent.orchestrator import AgentOrchestrator
from backend.app.api.routes import router as api_router
from backend.app.core.config import AppSettings, PROJECT_ROOT, load_app_settings
from backend.app.core.rate_limit import SlidingWindowRateLimiter
from backend.app.db.session import create_db_engine, create_session_factory
from backend.app.integrations.crm_webhook import CRMWebhookDispatcher
from backend.app.llm.base import LLMProvider
from backend.app.llm.factory import create_llm_provider
from backend.app.observability.logger import StructuredLogger
from backend.app.observability.metrics import MetricsCollector
from backend.app.rag.retriever import LazyPolicyRetriever
from backend.app.services.redis_session_store import RedisSessionStore
from backend.app.services.session_store import InMemorySessionStore, SessionStore
from backend.app.speech.base import SpeechToTextProvider, TextToSpeechProvider
from backend.app.speech.factory import create_stt_provider, create_tts_provider


def _build_default_db_factory(settings: AppSettings) -> sessionmaker[Session] | None:
    if not settings.database_url:
        return None
    engine = create_db_engine(settings.database_url)
    return create_session_factory(engine)


def create_app(
    *,
    settings: AppSettings | None = None,
    session_store: SessionStore | None = None,
    db_session_factory: sessionmaker[Session] | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    llm_provider: LLMProvider | None = None,
    orchestrator: AgentOrchestrator | None = None,
    faq_retriever: Callable[[str, str | None], dict[str, Any]] | None = None,
    structured_logger: StructuredLogger | None = None,
    metrics: MetricsCollector | None = None,
    stt_provider: SpeechToTextProvider | None = None,
    tts_provider: TextToSpeechProvider | None = None,
    crm_dispatcher: CRMWebhookDispatcher | None = None,
    static_root: Path = PROJECT_ROOT,
) -> FastAPI:
    """Create and configure the VoxAssist FastAPI application."""
    resolved_settings = settings or load_app_settings()
    if session_store is not None:
        resolved_store = session_store
    elif resolved_settings.session_store_backend == "redis":
        resolved_store = RedisSessionStore(
            redis_url=resolved_settings.redis_url,
            ttl_seconds=resolved_settings.session_ttl_seconds,
        )
    else:
        resolved_store = InMemorySessionStore(
            ttl_seconds=resolved_settings.session_ttl_seconds
        )
    resolved_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=resolved_settings.rate_limit_per_minute,
        window_seconds=60.0,
    )
    resolved_logger = structured_logger or StructuredLogger(
        log_file=PROJECT_ROOT / "logs" / "voxassist.jsonl"
    )
    resolved_metrics = metrics or MetricsCollector()
    resolved_stt = stt_provider or create_stt_provider(resolved_settings)
    if resolved_settings.stt_provider == "whisper" and hasattr(resolved_stt, "warmup"):
        threading.Thread(target=resolved_stt.warmup, daemon=True).start()
    resolved_tts = tts_provider or create_tts_provider(resolved_settings)
    resolved_crm = crm_dispatcher or CRMWebhookDispatcher.from_settings(resolved_settings)
    resolved_llm = llm_provider or create_llm_provider(resolved_settings)
    if faq_retriever is not None:
        resolved_faq_retriever = faq_retriever
    else:
        lazy_rag = LazyPolicyRetriever(
            kb_dir=Path(resolved_settings.rag_kb_dir),
            index_dir=Path(resolved_settings.rag_index_dir),
            embedding_model=resolved_settings.rag_embedding_model,
            min_similarity_threshold=resolved_settings.rag_min_similarity_threshold,
            top_k=resolved_settings.rag_top_k,
        )
        resolved_faq_retriever = lazy_rag.retrieve
        if resolved_settings.llm_provider == "ollama":
            threading.Thread(target=lazy_rag.warmup, daemon=True).start()

    resolved_orchestrator = orchestrator or AgentOrchestrator(
        llm_provider=resolved_llm,
        max_history_turns=resolved_settings.max_history_turns,
        faq_retriever=resolved_faq_retriever,
        crm_dispatcher=resolved_crm,
    )

    if db_session_factory is not None:
        resolved_db_factory: sessionmaker[Session] | None = db_session_factory
    else:
        resolved_db_factory = _build_default_db_factory(resolved_settings)

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    app.state.settings = resolved_settings
    app.state.session_store = resolved_store
    app.state.db_session_factory = resolved_db_factory
    app.state.rate_limiter = resolved_limiter
    app.state.llm_provider = resolved_llm
    app.state.orchestrator = resolved_orchestrator
    app.state.structured_logger = resolved_logger
    app.state.metrics = resolved_metrics
    app.state.stt_provider = resolved_stt
    app.state.tts_provider = resolved_tts
    app.state.crm_dispatcher = resolved_crm
    app.state.static_root = static_root

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            payload = {"error": exc.detail["error"], "code": exc.detail.get("code", "HTTP_ERROR")}
        else:
            payload = {"error": str(exc.detail), "code": "HTTP_ERROR"}
        return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid request payload.", "code": "VALIDATION_ERROR"},
        )

    app.include_router(api_router)

    @app.middleware("http")
    async def disable_static_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith(("/js/", "/css/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    css_dir = static_root / "css"
    js_dir = static_root / "js"
    if css_dir.is_dir():
        app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
    if js_dir.is_dir():
        app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = static_root / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail={"error": "Not Found", "code": "NOT_FOUND"})
        return FileResponse(index_path)

    return app


app = create_app()
