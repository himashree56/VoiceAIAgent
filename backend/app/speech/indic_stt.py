from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
import tempfile
import time
from typing import Any

from backend.app.speech.base import SpeechProviderError, SpeechToTextProvider, STTResult
from backend.app.speech.whisper_stt import (
    MAX_AUDIO_BYTES,
    _CONTENT_TYPE_SUFFIX,
    _decode_audio_to_16k_mono,
    _normalize_whisper_lang,
)


class IndicTransformersSTTProvider(SpeechToTextProvider):
    """Dedicated Telugu/Indic ASR provider using Hugging Face Whisper fine-tunes on CPU/GPU."""

    provider_name = "indic_transformers"

    def __init__(
        self,
        *,
        model_id: str = "vasista22/whisper-telugu-base",
        language: str = "te",
        device: str = "cpu",
        local_files_only: bool = False,
        loader: Callable[[], tuple[Any, Any]] | None = None,
    ) -> None:
        self._model_id = model_id
        self._language = _normalize_whisper_lang(language)
        self._device = device
        self._local_files_only = local_files_only
        self._loader = loader
        self._processor: Any | None = None
        self._model: Any | None = None

    def _get_or_load(self) -> tuple[Any, Any]:
        if self._processor is not None and self._model is not None:
            return self._processor, self._model
        if self._loader is not None:
            self._processor, self._model = self._loader()
            return self._processor, self._model

        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise SpeechProviderError(
                "transformers and torch are required for Indic ASR models.",
                code="STT_UNAVAILABLE",
                status_code=501,
            ) from exc

        processor = WhisperProcessor.from_pretrained(
            self._model_id,
            local_files_only=self._local_files_only,
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            self._model_id,
            local_files_only=self._local_files_only,
        )
        # Some community Whisper fine-tunes (e.g. vasista22/whisper-telugu-base) ship
        # suppress_tokens=[] which crashes transformers 4.45.x with IndexError.
        for cfg in (getattr(model, "generation_config", None), getattr(model, "config", None)):
            if cfg is not None:
                if getattr(cfg, "suppress_tokens", None) == []:
                    cfg.suppress_tokens = None
                if getattr(cfg, "begin_suppress_tokens", None) == []:
                    cfg.begin_suppress_tokens = None
        target_device = self._device
        if target_device == "cuda" and not torch.cuda.is_available():
            target_device = "cpu"
        model.to(target_device)
        model.eval()
        self._processor = processor
        self._model = model
        return processor, model

    def warmup(self) -> None:
        """Eagerly load the Indic ASR model and processor."""
        self._get_or_load()

    def _transcribe_sync(self, audio_bytes: bytes, *, content_type: str) -> STTResult:
        started = time.perf_counter()
        processor, model = self._get_or_load()
        suffix = _CONTENT_TYPE_SUFFIX.get(content_type.lower().split(";")[0].strip(), ".wav")

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                temp_path = Path(tmp.name)

            audio_array = _decode_audio_to_16k_mono(temp_path) if self._loader is None else audio_bytes
            if self._loader is None and hasattr(audio_array, "size") and audio_array.size == 0:
                return STTResult(
                    text="",
                    language=self._language,
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    provider=self.provider_name,
                )

            import torch

            inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
            input_features = inputs.input_features
            if hasattr(model, "device"):
                input_features = input_features.to(model.device)

            forced_decoder_ids = None
            if hasattr(processor, "get_decoder_prompt_ids"):
                forced_decoder_ids = processor.get_decoder_prompt_ids(
                    language=self._language, task="transcribe"
                )

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": 128,
                "repetition_penalty": 1.1,
            }
            if forced_decoder_ids is not None:
                gen_kwargs["forced_decoder_ids"] = forced_decoder_ids

            with torch.no_grad():
                predicted_ids = model.generate(input_features, **gen_kwargs)

            decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)
            text = str(decoded[0]).strip() if decoded else ""
            return STTResult(
                text=text,
                language=self._language,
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
            content_type=content_type,
        )


class HybridMultilingualSTTProvider(SpeechToTextProvider):
    """Routes specific languages (e.g. Telugu 'te') to dedicated Indic ASR models, others to default STT."""

    def __init__(
        self,
        *,
        default_provider: SpeechToTextProvider,
        language_providers: dict[str, SpeechToTextProvider],
    ) -> None:
        self._default_provider = default_provider
        self._language_providers = {
            _normalize_whisper_lang(lang): provider
            for lang, provider in language_providers.items()
        }
        self.provider_name = getattr(default_provider, "provider_name", "hybrid_stt")

    def warmup(self) -> None:
        if hasattr(self._default_provider, "warmup"):
            self._default_provider.warmup()

    def _select_provider(self, language: str | None) -> SpeechToTextProvider:
        if language and language.strip().lower() != "auto":
            norm = _normalize_whisper_lang(language)
            if norm in self._language_providers:
                return self._language_providers[norm]
        return self._default_provider

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        content_type: str = "audio/wav",
    ) -> STTResult:
        provider = self._select_provider(language)
        return await provider.transcribe(
            audio_bytes,
            language=language,
            content_type=content_type,
        )
