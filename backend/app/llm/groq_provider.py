from __future__ import annotations

import json
import time
from typing import Any

import httpx

from backend.app.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResult, ToolCall


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    """Optional Groq Cloud OpenAI-compatible chat provider."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "llama-3.1-8b-instant",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model
        self._timeout = timeout_seconds
        self._external_client = client

    def _serialize_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "assistant" and msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool":
                entry["tool_call_id"] = msg.tool_call_id or "call_1"
                if msg.name:
                    entry["name"] = msg.name
            serialized.append(entry)
        return serialized

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        if not self._api_key:
            raise LLMProviderError(
                "Missing GROQ_API_KEY for Groq provider.",
                code="MISSING_API_KEY",
                status_code=500,
            )

        body: dict[str, Any] = {
            "model": self._model,
            "messages": self._serialize_messages(messages),
            "temperature": 0.4,
            "max_tokens": 256,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        started = time.perf_counter()
        try:
            if self._external_client is not None:
                response = await self._external_client.post(
                    GROQ_CHAT_URL,
                    headers=headers,
                    json=body,
                    timeout=self._timeout,
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(GROQ_CHAT_URL, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                "Groq took too long to respond. Please try again.",
                code="TIMEOUT",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(
                "Network error contacting Groq API.",
                code="NETWORK_ERROR",
                status_code=502,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            payload = response.json()
        except Exception:
            payload = {}

        if response.status_code in (401, 403):
            raise LLMProviderError("Invalid Groq API credentials.", code="INVALID_API_KEY", status_code=502)
        if response.status_code == 429:
            raise LLMProviderError("Groq rate limit reached.", code="RATE_LIMIT", status_code=429)
        if response.status_code >= 400:
            raise LLMProviderError("Groq API error.", code="UPSTREAM_ERROR", status_code=502)

        choices = payload.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMProviderError("Invalid Groq response payload.", code="INVALID_RESPONSE", status_code=502)

        message = choices[0].get("message") or {}
        content = str(message.get("content") or "").strip()
        parsed_calls: list[ToolCall] = []
        malformed = False

        for idx, item in enumerate(message.get("tool_calls") or [], start=1):
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                malformed = True
                continue
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                malformed = True
                continue
            if not isinstance(args, dict):
                malformed = True
                continue
            parsed_calls.append(
                ToolCall(
                    id=str(item.get("id") or f"call_{idx}"),
                    name=fn["name"].strip(),
                    arguments=args,
                )
            )

        return LLMResult(
            content=content,
            tool_calls=parsed_calls,
            raw_model=str(payload.get("model") or self._model),
            latency_ms=latency_ms,
            malformed_tool_payload=malformed,
        )
