from __future__ import annotations

from backend.app.core.config import AppSettings
from backend.app.speech.base import SpeechToTextProvider, TextToSpeechProvider
from backend.app.speech.indic_stt import HybridMultilingualSTTProvider, IndicTransformersSTTProvider
from backend.app.speech.streaming_tts import LocalStreamingTTSProvider
from backend.app.speech.whisper_stt import FasterWhisperSTTProvider, MockSTTProvider


def create_stt_provider(settings: AppSettings) -> SpeechToTextProvider:
    """Create the configured Speech-to-Text provider."""
    if settings.stt_provider == "mock":
        return MockSTTProvider()
    default_stt = FasterWhisperSTTProvider(
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    if settings.stt_provider == "whisper" and settings.enable_indic_te_asr:
        telugu_stt = IndicTransformersSTTProvider(
            model_id=settings.indic_te_asr_model,
            language="te",
            device=settings.whisper_device,
        )
        return HybridMultilingualSTTProvider(
            default_provider=default_stt,
            language_providers={"te": telugu_stt},
        )
    return default_stt


def create_tts_provider(settings: AppSettings) -> TextToSpeechProvider:
    """Create the configured streaming Text-to-Speech provider."""
    return LocalStreamingTTSProvider(mode=settings.tts_provider)
