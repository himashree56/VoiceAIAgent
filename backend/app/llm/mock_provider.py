from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from backend.app.llm.base import LLMMessage, LLMProvider, LLMResult


class MockLLMProvider(LLMProvider):
    """Deterministic mock LLM provider for offline testing without Ollama or Groq."""

    provider_name = "mock"

    def __init__(
        self,
        responses: list[LLMResult | Exception] | None = None,
        handler: Callable[[list[LLMMessage], list[dict[str, Any]] | None], LLMResult] | None = None,
    ) -> None:
        self._queue: deque[LLMResult | Exception] = deque(responses or [])
        self._handler = handler
        self.recorded_calls: list[tuple[list[LLMMessage], list[dict[str, Any]] | None]] = []

    def push(self, item: LLMResult | Exception) -> None:
        self._queue.append(item)

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        self.recorded_calls.append((list(messages), tools))
        if self._queue:
            next_item = self._queue.popleft()
            if isinstance(next_item, Exception):
                raise next_item
            return next_item

        if self._handler is not None:
            return self._handler(messages, tools)

        return LLMResult(
            content="Hello! How can I help with your order or support question today?",
            raw_model="mock-v1",
            latency_ms=1.0,
        )
