from __future__ import annotations

from backend.app.core.config import AppSettings
from backend.app.llm.base import LLMProvider
from backend.app.llm.groq_provider import GroqProvider
from backend.app.llm.mock_provider import MockLLMProvider
from backend.app.llm.ollama_provider import OllamaProvider


def create_llm_provider(settings: AppSettings) -> LLMProvider:
    """Instantiate the configured LLMProvider from application settings."""
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "groq":
        return GroqProvider(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "mock":
        return MockLLMProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
