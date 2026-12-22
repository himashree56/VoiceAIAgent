from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
import tempfile
import time
from typing import Any

from backend.app.speech.base import SpeechProviderError, SpeechToTextProvider, STTResult


_CONTENT_TYPE_SUFFIX = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
}

MAX_AUDIO_BYTES = 15 * 1024 * 1024
LANGUAGE_INITIAL_PROMPTS: dict[str, str] = {
    "en": "VoxAssist customer support. Orders: ORD1001, ORD1004, ORD1005, ORD1007. Customers: CUST101, CUST102, CUST103.",
    "hi": "नमस्ते, मेरा ऑर्डर ORD1004 कहाँ है? ग्राहक आईडी CUST102, रिटर्न और रिफंड।",
    "te": "నమస్కారం, నా ఆర్డర్ ORD1007 ఎక్కడ ఉంది? కస్టమర్ ఐడి CUST103, రిటర్న్ మరియు రీఫండ్.",
}


def _normalize_whisper_lang(raw_lang: str | None) -> str:
    cleaned = (raw_lang or "en").strip().lower().split("-")[0]
    if cleaned in {"en", "hi", "te"}:
        return cleaned
    return "en"


def _decode_audio_to_16k_mono(path: Path) -> Any:
    """Decode WAV/WebM/OGG/MP3 audio via PyAV into 16kHz mono float32 ndarray (av>=15 compatible)."""
    import av  # type: ignore[import-not-found]
    import numpy as np

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


class FasterWhisperSTTProvider(SpeechToTextProvider):
    """Local faster-whisper STT provider with lazy model loading and safe temp-file cleanup."""

    provider_name = "faster_whisper"

    def __init__(
        self,
        *,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        local_files_only: bool = False,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._cpu_threads = max(1, int(cpu_threads))
        self._local_files_only = local_files_only
        self._model_loader = model_loader
        self._model: Any | None = None

    def _get_or_load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_loader is not None:
            self._model = self._model_loader()
            return self._model

        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SpeechProviderError(
                "faster-whisper is not installed locally. Install faster-whisper or use browser Web Speech STT.",
                code="STT_UNAVAILABLE",
                status_code=501,
            ) from exc

        self._model = WhisperModel(
            self._model_size,
            device=self._device,
            compute_type=self._compute_type,
            cpu_threads=self._cpu_threads,
            local_files_only=self._local_files_only,
        )
        return self._model

    def warmup(self) -> None:
        """Eagerly load the local faster-whisper model (safe for background startup warmup)."""
        self._get_or_load_model()

    def _transcribe_sync(
        self,
        audio_bytes: bytes,
        *,
        language: str | None,
        content_type: str,
    ) -> STTResult:
        started = time.perf_counter()
        model = self._get_or_load_model()
        suffix = _CONTENT_TYPE_SUFFIX.get(content_type.lower().split(";")[0].strip(), ".wav")
        lang_hint = _normalize_whisper_lang(language) if language and language != "auto" else None

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                temp_path = Path(tmp.name)

            transcribe_input: Any = str(temp_path)
            if self._model_loader is None:
                transcribe_input = _decode_audio_to_16k_mono(temp_path)

            prompt = LANGUAGE_INITIAL_PROMPTS.get(lang_hint) if lang_hint else None
            try:
                kwargs: dict[str, Any] = {
                    "language": lang_hint,
                    "vad_filter": True,
                    "beam_size": 1,
                    "condition_on_previous_text": False,
                }
                if prompt:
                    kwargs["initial_prompt"] = prompt
                segments, info = model.transcribe(transcribe_input, **kwargs)
            except TypeError:
                segments, info = model.transcribe(
                    transcribe_input, language=lang_hint, vad_filter=True
                )
            except Exception:
                segments, info = model.transcribe(transcribe_input, language=lang_hint)
            text_parts = [str(getattr(seg, "text", "")).strip() for seg in segments]
            joined = " ".join(part for part in text_parts if part).strip()
            detected_lang = _normalize_whisper_lang(getattr(info, "language", lang_hint))
            return STTResult(
                text=joined,
                language=detected_lang,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                provider=self.provider_name,
            )
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        content_type: str = "audio/wav",
    ) -> STTResult:
        if not audio_bytes:
            raise SpeechProviderError(
                "Audio payload is empty.",
                code="EMPTY_AUDIO",
                status_code=400,
            )
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise SpeechProviderError(
                "Audio payload exceeds 15 MB limit.",
                code="AUDIO_TOO_LARGE",
                status_code=413,
            )
        return await asyncio.to_thread(
            self._transcribe_sync,
            audio_bytes,
            language=language,
            content_type=content_type,
        )


class MockSTTProvider(SpeechToTextProvider):
    """Deterministic STT provider for offline tests and validation."""

    provider_name = "mock"

    def __init__(self, *, transcript: str = "Where is my order ORD1005?", language: str = "en") -> None:
        self._transcript = transcript
        self._language = language

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        content_type: str = "audio/wav",
    ) -> STTResult:
        if not audio_bytes:
            raise SpeechProviderError("Audio payload is empty.", code="EMPTY_AUDIO", status_code=400)
        resolved_lang = _normalize_whisper_lang(language) if language and language != "auto" else self._language
        return STTResult(
            text=self._transcript,
            language=resolved_lang,
            duration_ms=1.0,
            provider=self.provider_name,
        )
