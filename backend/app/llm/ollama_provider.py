from __future__ import annotations

from collections.abc import AsyncIterator
import json
import re
import time
from typing import Any

import httpx

from backend.app.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResult, ToolCall


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_fallback_tool_json(content: str) -> tuple[list[ToolCall], bool]:
    """Extract a JSON tool-call envelope if a local model emits JSON text instead of native tool_calls."""
    cleaned = content.strip()
    if not cleaned:
        return [], False

    candidate = cleaned
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        candidate = match.group(1).strip()

    if not candidate.startswith("{"):
        return [], False

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Looks like JSON tool syntax that was truncated or malformed
        if '"tool_name"' in candidate or '"name"' in candidate:
            return [], True
        return [], False

    if not isinstance(parsed, dict):
        return [], False

    tool_name = parsed.get("tool_name") or parsed.get("name")
    arguments = parsed.get("arguments", {})
    if isinstance(tool_name, str) and tool_name.strip():
        if not isinstance(arguments, dict):
            return [], True
        return [ToolCall(id="call_fallback_1", name=tool_name.strip(), arguments=arguments)], False

    return [], False


class OllamaProvider(LLMProvider):
    """Local Ollama /api/chat provider with native tool-calling and JSON fallback parsing."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2:3b",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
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
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool" and msg.name:
                entry["tool_name"] = msg.name
            serialized.append(entry)
        return serialized

    def _parse_response(self, payload: dict[str, Any], latency_ms: float) -> LLMResult:
        message = payload.get("message")
        if not isinstance(message, dict):
            raise LLMProviderError(
                "Received an invalid response from Ollama.",
                code="INVALID_RESPONSE",
                status_code=502,
            )

        content = str(message.get("content") or "").strip()
        raw_tool_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        malformed = False

        if isinstance(raw_tool_calls, list):
            for idx, item in enumerate(raw_tool_calls, start=1):
                fn = item.get("function") if isinstance(item, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    malformed = True
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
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

        if not parsed_calls and content:
            fallback_calls, fallback_malformed = parse_fallback_tool_json(content)
            if fallback_calls:
                parsed_calls = fallback_calls
                content = ""
            elif fallback_malformed:
                malformed = True

        if not parsed_calls and not content and not malformed:
            raise LLMProviderError(
                "Received an empty response from Ollama.",
                code="INVALID_RESPONSE",
                status_code=502,
            )

        return LLMResult(
            content=content,
            tool_calls=parsed_calls,
            raw_model=str(payload.get("model") or self._model),
            latency_ms=latency_ms,
            malformed_tool_payload=malformed,
        )

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": self._serialize_messages(messages),
            "stream": False,
            "keep_alive": "15m",
            "options": {"num_ctx": 2048, "num_predict": 220},
        }
        if tools:
            body["tools"] = tools

        started = time.perf_counter()
        try:
            if self._external_client is not None:
                response = await self._external_client.post(
                    f"{self._base_url}/api/chat",
                    json=body,
                    timeout=self._timeout,
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(f"{self._base_url}/api/chat", json=body)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                "Ollama took too long to respond. Please try again.",
                code="TIMEOUT",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(
                "Could not connect to Ollama. Make sure Ollama is running locally.",
                code="OLLAMA_UNAVAILABLE",
                status_code=502,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000.0

        try:
            payload = response.json()
        except Exception:
            payload = {}

        if response.status_code >= 400:
            err_msg = str(payload.get("error") or "")
            if response.status_code == 404 or "not found" in err_msg.lower():
                raise LLMProviderError(
                    f"Ollama model '{self._model}' is unavailable.",
                    code="MODEL_UNAVAILABLE",
                    status_code=502,
                )
            raise LLMProviderError(
                "Ollama returned an error. Please try again.",
                code="UPSTREAM_ERROR",
                status_code=502,
            )

        return self._parse_response(payload, latency_ms)

    async def stream_chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream NDJSON tokens from Ollama /api/chat while protecting tool-call JSON from TTS output."""
        body: dict[str, Any] = {
            "model": self._model,
            "messages": self._serialize_messages(messages),
            "stream": True,
            "keep_alive": "15m",
            "options": {"num_ctx": 2048, "num_predict": 220},
        }
        if tools:
            body["tools"] = tools

        started = time.perf_counter()
        content_parts: list[str] = []
        raw_tool_calls: list[dict[str, Any]] = []
        model_name = self._model
        buffered_tool_like: bool | None = None

        async def _consume_stream(client: httpx.AsyncClient) -> AsyncIterator[dict[str, Any]]:
            nonlocal model_name, buffered_tool_like
            async with client.stream(
                "POST",
                f"{self._base_url}/api/chat",
                json=body,
                timeout=self._timeout,
            ) as response:
                if response.status_code >= 400:
                    err_bytes = await response.aread()
                    try:
                        err_payload = json.loads(err_bytes.decode("utf-8", errors="ignore"))
                    except Exception:
                        err_payload = {}
                    err_msg = str(err_payload.get("error") or "")
                    if response.status_code == 404 or "not found" in err_msg.lower():
                        raise LLMProviderError(
                            f"Ollama model '{self._model}' is unavailable.",
                            code="MODEL_UNAVAILABLE",
                            status_code=502,
                        )
                    raise LLMProviderError(
                        "Ollama returned an error. Please try again.",
                        code="UPSTREAM_ERROR",
                        status_code=502,
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("model"):
                        model_name = str(chunk["model"])
                    msg = chunk.get("message") or {}
                    if isinstance(msg, dict):
                        if isinstance(msg.get("tool_calls"), list):
                            raw_tool_calls.extend(msg["tool_calls"])
                        delta = str(msg.get("content") or "")
                        if delta:
                            content_parts.append(delta)
                            if buffered_tool_like is None:
                                stripped = "".join(content_parts).lstrip()
                                if stripped:
                                    buffered_tool_like = bool(tools) and (
                                        stripped.startswith("{") or stripped.startswith("```")
                                    )
                            if buffered_tool_like is False:
                                yield {"type": "token", "delta": delta}

        try:
            if self._external_client is not None:
                async for ev in _consume_stream(self._external_client):
                    yield ev
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    async for ev in _consume_stream(client):
                        yield ev
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                "Ollama took too long to respond. Please try again.",
                code="TIMEOUT",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(
                "Could not connect to Ollama. Make sure Ollama is running locally.",
                code="OLLAMA_UNAVAILABLE",
                status_code=502,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        assembled_payload = {
            "model": model_name,
            "message": {
                "content": "".join(content_parts),
                "tool_calls": raw_tool_calls,
            },
        }
        result = self._parse_response(assembled_payload, latency_ms)
        if buffered_tool_like is True and result.content and not result.tool_calls:
            yield {"type": "token", "delta": result.content}
        yield {"type": "result", "result": result}
