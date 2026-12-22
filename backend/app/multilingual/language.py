from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from backend.app.services.session_store import LanguagePreference, SupportedLanguage


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]+")

SPEECH_LOCALES: dict[SupportedLanguage, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "te": "te-IN",
}

LANGUAGE_NAMES: dict[SupportedLanguage, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}

HINGLISH_CUES = {
    "mera", "meri", "mere", "kaha", "kahan", "kaise", "kab", "kyu", "kyon", "kya",
    "chahiye", "karna", "karo", "kijiye", "sakta", "sakti", "nahi", "nahin", "haan",
    "batao", "bataiye", "wapas", "paisa", "paise", "samajh", "madad", "dhanyavaad",
    "namaste", "kripya", "aaya", "aayega", "abhi", "hai", "hain", "ho",
}

TENGLISH_CUES = {
    "naa", "naaku", "ekkada", "epudu", "eppudu", "ela", "cheyyali", "cheyali", "cheyandi",
    "kavali", "kaavali", "vaddu", "avunu", "cheppandi", "ivvandi", "dabbulu", "sahayam",
    "namaskaram", "enti", "undi", "undhi", "rojulu", "vasthundi", "vastundi", "ledu",
}

# Canonical English policy term expansions for non-English & transliterated RAG queries
_MULTILINGUAL_POLICY_MAP: list[tuple[str, str]] = [
    # Hindi (Devanagari + Hinglish)
    ("ऑर्डर", "order"),
    ("डिलीवरी", "shipping delivery standard business days"),
    ("शिपिंग", "shipping delivery charges timeline"),
    ("रिटर्न", "return policy window eligible days"),
    ("वापस", "return policy window"),
    ("वापसी", "return refund policy"),
    ("रिफंड", "refund processing timeline payment method"),
    ("पैसा", "refund payment"),
    ("पैसे", "refund payment"),
    ("कैंसल", "cancel cancellation policy order"),
    ("रद्द", "cancel cancellation policy order"),
    ("वारंटी", "warranty policy coverage months"),
    ("पेमेंट", "payment methods failed disputed"),
    ("भुगतान", "payment methods failed disputed"),
    ("वाउचर", "digital gift voucher non-returnable"),
    ("लैपटॉप", "laptop AeroBook Pro electronics"),
    ("ईयरबड्स", "earbuds PulseBuds Wireless ANC"),
    ("फ्लास्क", "flask EcoTherm"),
    # Telugu (Telugu script + Tenglish)
    ("ఆర్డర్", "order"),
    ("డెలివరీ", "shipping delivery standard business days"),
    ("షిప్పింగ్", "shipping delivery charges timeline"),
    ("రిటర్న్", "return policy window eligible days"),
    ("తిరిగి", "return policy window"),
    ("రీఫండ్", "refund processing timeline payment method"),
    ("డబ్బులు", "refund payment"),
    ("క్యాన్సల్", "cancel cancellation policy order"),
    ("రద్దు", "cancel cancellation policy order"),
    ("వారంటీ", "warranty policy coverage months"),
    ("పేమెంట్", "payment methods failed disputed"),
    ("చెల్లింపు", "payment methods failed disputed"),
    ("వోచర్", "digital gift voucher non-returnable"),
    ("ల్యాప్‌టాప్", "laptop AeroBook Pro electronics"),
    ("ఇయర్‌బడ్స్", "earbuds PulseBuds Wireless ANC"),
    # Romanized Hinglish / Tenglish domain words
    ("wapas", "return policy"),
    ("paise", "refund payment"),
    ("paisa", "refund payment"),
    ("dabbulu", "refund payment"),
    ("rojulu", "days window"),
    ("enni", "how many"),
    ("kaha", "where status tracking"),
    ("kahan", "where status tracking"),
    ("ekkada", "where status tracking"),
    ("vasthundi", "delivery shipping timeline"),
    ("vastundi", "delivery shipping timeline"),
    ("aayega", "delivery shipping timeline"),
    ("ho sakta", "allowed policy"),
    ("cheyyali", "how to process"),
    ("cheyali", "how to process"),
]


@dataclass(frozen=True)
class LanguageDetectionResult:
    language: SupportedLanguage
    speech_locale: str
    method: Literal["explicit", "script", "code_switch", "fallback"]
    is_code_switched: bool


def detect_language(
    text: str,
    *,
    preference: LanguagePreference = "auto",
    fallback: SupportedLanguage = "en",
) -> LanguageDetectionResult:
    """Detect active language from explicit preference, Unicode script, or Romanized code-switch cues."""
    cleaned = text.strip()
    has_devanagari = bool(_DEVANAGARI_RE.search(cleaned))
    has_telugu = bool(_TELUGU_RE.search(cleaned))
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(cleaned)]
    latin_set = set(latin_words)

    if has_devanagari:
        return LanguageDetectionResult(
            language="hi",
            speech_locale=SPEECH_LOCALES["hi"],
            method="script",
            is_code_switched=bool(latin_words),
        )

    if has_telugu:
        return LanguageDetectionResult(
            language="te",
            speech_locale=SPEECH_LOCALES["te"],
            method="script",
            is_code_switched=bool(latin_words),
        )

    if preference in ("en", "hi", "te"):
        is_mixed = False
        if preference == "hi" and (latin_set - HINGLISH_CUES):
            is_mixed = bool(latin_set & HINGLISH_CUES)
        elif preference == "te" and (latin_set - TENGLISH_CUES):
            is_mixed = bool(latin_set & TENGLISH_CUES)
        return LanguageDetectionResult(
            language=preference,
            speech_locale=SPEECH_LOCALES[preference],
            method="explicit",
            is_code_switched=is_mixed,
        )

    # Auto mode: check Romanized Hinglish / Tenglish code-switching cues
    hi_hits = len(latin_set & HINGLISH_CUES)
    te_hits = len(latin_set & TENGLISH_CUES)

    if te_hits > 0 and te_hits >= hi_hits:
        return LanguageDetectionResult(
            language="te",
            speech_locale=SPEECH_LOCALES["te"],
            method="code_switch",
            is_code_switched=len(latin_set - TENGLISH_CUES) > 0,
        )

    if hi_hits > 0:
        return LanguageDetectionResult(
            language="hi",
            speech_locale=SPEECH_LOCALES["hi"],
            method="code_switch",
            is_code_switched=len(latin_set - HINGLISH_CUES) > 0,
        )

    return LanguageDetectionResult(
        language=fallback,
        speech_locale=SPEECH_LOCALES[fallback],
        method="fallback",
        is_code_switched=False,
    )


def normalize_policy_query(query: str) -> str:
    """Expand non-English and code-switched policy queries with canonical English terms for FAISS."""
    cleaned = query.strip()
    if not cleaned:
        return cleaned

    expansions: list[str] = []
    lowered = cleaned.lower()
    for token, english_terms in _MULTILINGUAL_POLICY_MAP:
        if token in cleaned or token in lowered:
            expansions.append(english_terms)

    if not expansions:
        return cleaned
    return f"{cleaned} {' '.join(expansions)}"
