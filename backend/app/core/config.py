from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


class Settings(BaseModel):
    """Centralized server-side database configuration."""

    database_url: str = Field(..., min_length=1)
    test_database_url: str | None = None

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("DATABASE_URL must not be blank.")
        if "://" not in cleaned:
            raise ValueError("DATABASE_URL must be a valid SQLAlchemy URL (e.g., postgresql+psycopg://...).")
        return cleaned

    @field_validator("test_database_url")
    @classmethod
    def validate_test_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AppSettings(BaseModel):
    """FastAPI application, session, and LLM provider configuration loaded from environment variables."""

    app_name: str = "VoxAssist API"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    session_ttl_seconds: int = Field(default=1800, ge=60, le=86400)
    max_history_turns: int = Field(default=8, ge=1, le=20)
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)
    log_level: str = "INFO"
    database_url: str | None = None
    test_database_url: str | None = None

    llm_provider: Literal["ollama", "groq", "mock"] = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = Field(default=180.0, gt=0.0, le=300.0)

    rag_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rag_min_similarity_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_index_dir: str = str(PROJECT_ROOT / "backend" / "data" / "faiss_index")
    rag_kb_dir: str = str(PROJECT_ROOT / "backend" / "app" / "knowledge_base")

    session_store_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"

    stt_provider: Literal["browser", "whisper", "mock"] = "browser"
    whisper_model_size: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    enable_indic_te_asr: bool = True
    indic_te_asr_model: str = "vasista22/whisper-telugu-base"
    tts_provider: Literal["browser_stream", "windows_sapi"] = "browser_stream"

    jwt_secret_key: str = "voxassist-dev-secret-change-in-production"
    jwt_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    require_oauth_token: bool = False

    crm_webhook_url: str | None = None
    crm_webhook_secret: str | None = None
    crm_webhook_token: str | None = None
    crm_oauth_token_url: str | None = None
    crm_client_id: str | None = None
    crm_client_secret: str | None = None
    crm_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)

    @field_validator("database_url", "test_database_url")
    @classmethod
    def validate_optional_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if "://" not in cleaned:
            raise ValueError("Database URL must be a valid SQLAlchemy connection string.")
        return cleaned


def _maybe_load_dotenv(env_path: Path | None) -> None:
    if env_path is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


def load_settings(env_path: Path | None = DEFAULT_ENV_PATH) -> Settings:
    """Load required database configuration from environment variables without overriding existing vars."""
    _maybe_load_dotenv(env_path)

    raw_database_url = os.environ.get("DATABASE_URL")
    if not raw_database_url or not raw_database_url.strip():
        raise ConfigurationError(
            "Missing required environment variable: DATABASE_URL. "
            "Set DATABASE_URL in your environment or .env file."
        )

    raw_test_url = os.environ.get("TEST_DATABASE_URL")
    try:
        return Settings(database_url=raw_database_url, test_database_url=raw_test_url)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid database configuration: {exc}") from exc


def load_app_settings(env_path: Path | None = DEFAULT_ENV_PATH) -> AppSettings:
    """Load FastAPI application configuration with safe defaults for non-secret settings."""
    _maybe_load_dotenv(env_path)

    raw_timeout_ms = os.environ.get("LLM_TIMEOUT_MS")
    timeout_seconds = float(raw_timeout_ms) / 1000.0 if raw_timeout_ms else float(
        os.environ.get("LLM_TIMEOUT_SECONDS", "180.0")
    )

    try:
        return AppSettings(
            app_name=os.environ.get("APP_NAME", "VoxAssist API"),
            app_env=os.environ.get("APP_ENV", "development"),
            host=os.environ.get("BACKEND_HOST", "127.0.0.1"),
            port=int(os.environ.get("BACKEND_PORT", "8000")),
            session_ttl_seconds=int(os.environ.get("SESSION_TTL_SECONDS", "1800")),
            max_history_turns=int(os.environ.get("MAX_HISTORY_TURNS", "8")),
            rate_limit_per_minute=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60")),
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
            database_url=os.environ.get("DATABASE_URL"),
            test_database_url=os.environ.get("TEST_DATABASE_URL"),
            llm_provider=os.environ.get("LLM_PROVIDER", "ollama").strip().lower(),  # type: ignore[arg-type]
            ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").strip(),
            ollama_model=os.environ.get("OLLAMA_MODEL", "llama3.2:3b").strip(),
            groq_api_key=os.environ.get("GROQ_API_KEY"),
            groq_model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
            llm_timeout_seconds=timeout_seconds,
            rag_embedding_model=os.environ.get(
                "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ).strip(),
            rag_min_similarity_threshold=float(
                os.environ.get("RAG_MIN_SIMILARITY_THRESHOLD", "0.35")
            ),
            rag_top_k=int(os.environ.get("RAG_TOP_K", "4")),
            rag_index_dir=os.environ.get(
                "RAG_INDEX_DIR", str(PROJECT_ROOT / "backend" / "data" / "faiss_index")
            ),
            rag_kb_dir=os.environ.get(
                "RAG_KB_DIR", str(PROJECT_ROOT / "backend" / "app" / "knowledge_base")
            ),
            session_store_backend=os.environ.get("SESSION_STORE_BACKEND", "memory").strip().lower(),  # type: ignore[arg-type]
            redis_url=os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0").strip(),
            stt_provider=os.environ.get("STT_PROVIDER", "browser").strip().lower(),  # type: ignore[arg-type]
            whisper_model_size=os.environ.get("WHISPER_MODEL_SIZE", "base").strip(),
            whisper_device=os.environ.get("WHISPER_DEVICE", "cpu").strip(),
            whisper_compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "int8").strip(),
            enable_indic_te_asr=os.environ.get("ENABLE_INDIC_TE_ASR", "true").strip().lower()
            in {"1", "true", "yes"},
            indic_te_asr_model=os.environ.get(
                "INDIC_TE_ASR_MODEL", "vasista22/whisper-telugu-base"
            ).strip(),
            tts_provider=os.environ.get("TTS_PROVIDER", "browser_stream").strip().lower(),  # type: ignore[arg-type]
            jwt_secret_key=os.environ.get(
                "JWT_SECRET_KEY", "voxassist-dev-secret-change-in-production"
            ).strip(),
            jwt_ttl_seconds=int(os.environ.get("JWT_TTL_SECONDS", "3600")),
            require_oauth_token=os.environ.get("REQUIRE_OAUTH_TOKEN", "false").strip().lower()
            in {"1", "true", "yes"},
            crm_webhook_url=os.environ.get("CRM_WEBHOOK_URL") or None,
            crm_webhook_secret=os.environ.get("CRM_WEBHOOK_SECRET") or None,
            crm_webhook_token=os.environ.get("CRM_WEBHOOK_TOKEN") or None,
            crm_oauth_token_url=os.environ.get("CRM_OAUTH_TOKEN_URL") or None,
            crm_client_id=os.environ.get("CRM_CLIENT_ID") or None,
            crm_client_secret=os.environ.get("CRM_CLIENT_SECRET") or None,
            crm_timeout_seconds=float(os.environ.get("CRM_TIMEOUT_SECONDS", "5.0")),
        )
    except (ValidationError, ValueError) as exc:
        raise ConfigurationError(f"Invalid application configuration: {exc}") from exc
