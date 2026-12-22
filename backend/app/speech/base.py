from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import BaseModel, Field


class SpeechProviderError(RuntimeError):
    """Normalized error raised by local or external speech providers."""

    def __init__(self, message: str, *, code: str = "SPEECH_ERROR", status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class STTResult(BaseModel):
    """Normalized transcription returned by a SpeechToTextProvider."""

    text: str = ""
    language: str = "en"
    duration_ms: float = 0.0
    provider: str = "base"


class TTSChunk(BaseModel):
    """Single incremental speech synthesis chunk for low-latency playback."""

    index: int = Field(..., ge=0)
    text: str
    audio_bytes: bytes | None = None
    content_type: str = "text/plain"
    is_final: bool = False


class SpeechToTextProvider(ABC):
    """Abstract STT interface supporting browser Web Speech and local faster-whisper."""

    provider_name: str = "base"

    @abstractmethod
    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        content_type: str = "audio/wav",
    ) -> STTResult:
        """Transcribe raw audio bytes into normalized text and detected language."""


class TextToSpeechProvider(ABC):
    """Abstract streaming TTS interface for incremental low-latency spoken output."""

    provider_name: str = "base"

    @abstractmethod
    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "en",
    ) -> AsyncIterator[TTSChunk]:
        """Yield ordered sentence/audio chunks as soon as they are ready."""
