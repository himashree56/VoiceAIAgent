from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMProviderError(RuntimeError):
    """Normalized error raised by any LLM provider implementation."""

    def __init__(self, message: str, *, code: str = "LLM_ERROR", status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class ToolCall(BaseModel):
    """Structured tool invocation requested by an LLM."""

    id: str = "call_1"
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Normalized chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResult(BaseModel):
    """Normalized response returned from an LLM provider."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw_model: str | None = None
    latency_ms: float = 0.0
    malformed_tool_payload: bool = False


class LLMProvider(ABC):
    """Abstract interface allowing switching between Ollama, Groq, and Mock providers."""

    provider_name: str = "base"

    @abstractmethod
    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        """Send messages and optional tool schemas to the LLM and return a normalized result."""

    async def stream_chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield incremental token deltas followed by a final LLMResult event."""
        result = await self.chat(messages, tools=tools)
        if result.content and not result.tool_calls:
            yield {"type": "token", "delta": result.content}
        yield {"type": "result", "result": result}
