from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import os
import re
import subprocess
import tempfile
from pathlib import Path

from backend.app.speech.base import SpeechProviderError, TextToSpeechProvider, TTSChunk


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।\n])\s+")


def split_into_speech_chunks(text: str) -> list[str]:
    """Split text into natural spoken sentence chunks for low-latency TTS."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts or [cleaned]


class IncrementalSpeechSplitter:
    """Buffer streamed LLM deltas and emit complete speakable sentences immediately."""

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buffer += delta
        parts = _SENTENCE_SPLIT_RE.split(self._buffer)
        if len(parts) <= 1:
            return []
        self._buffer = parts[-1]
        return [part.strip() for part in parts[:-1] if part.strip()]

    def flush(self) -> str | None:
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None


def _synthesize_windows_sapi_wav(text: str, language: str = "en") -> bytes:
    """Synthesize a sentence to PCM WAV bytes using built-in Windows System.Speech when available."""
    if os.name != "nt":
        raise SpeechProviderError(
            "Windows SAPI WAV synthesis is only available on Windows.",
            code="TTS_UNAVAILABLE",
            status_code=501,
        )

    temp_wav: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_wav = Path(tmp.name)

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.SetOutputToWaveFile($env:VOXASSIST_TTS_OUT); "
            "$s.Speak($env:VOXASSIST_TTS_TEXT); "
            "$s.Dispose()"
        )
        env = dict(os.environ)
        env["VOXASSIST_TTS_OUT"] = str(temp_wav)
        env["VOXASSIST_TTS_TEXT"] = text
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not temp_wav.exists() or temp_wav.stat().st_size == 0:
            raise SpeechProviderError(
                "Local Windows TTS synthesis failed.",
                code="TTS_SYNTHESIS_FAILED",
                status_code=502,
            )
        return temp_wav.read_bytes()
    finally:
        if temp_wav is not None:
            temp_wav.unlink(missing_ok=True)


class LocalStreamingTTSProvider(TextToSpeechProvider):
    """Streaming TTS provider yielding sentence chunks as text or synthesized WAV audio."""

    def __init__(
        self,
        *,
        mode: str = "browser_stream",
        wav_synthesizer: Callable[[str, str], bytes] | None = None,
    ) -> None:
        self._mode = mode
        self._wav_synthesizer = wav_synthesizer
        self.provider_name = mode

    async def stream_synthesize(
        self,
        text: str,
        *,
        language: str = "en",
    ) -> AsyncIterator[TTSChunk]:
        chunks = split_into_speech_chunks(text)
        if not chunks:
            return

        total = len(chunks)
        for idx, sentence in enumerate(chunks):
            audio_bytes: bytes | None = None
            content_type = "text/plain"
            if self._mode == "windows_sapi" or self._wav_synthesizer is not None:
                synth = self._wav_synthesizer or _synthesize_windows_sapi_wav
                audio_bytes = await asyncio.to_thread(synth, sentence, language)
                content_type = "audio/wav"

            yield TTSChunk(
                index=idx,
                text=sentence,
                audio_bytes=audio_bytes,
                content_type=content_type,
                is_final=(idx == total - 1),
            )
