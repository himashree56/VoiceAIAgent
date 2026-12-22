from __future__ import annotations

import re

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "won": "1",
    "two": "2",
    "too": "2",
    "three": "3",
    "four": "4",
    "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "ate": "8",
    "nine": "9",
    # Devanagari digit words (common Hindi spoken forms)
    "शून्य": "0",
    "ज़ीरो": "0",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पांच": "5",
    "पाँच": "5",
    "छह": "6",
    "सात": "7",
    "आठ": "8",
    "नौ": "9",
}

_DIGIT_TOKEN_ALT = "|".join(sorted(_DIGIT_WORDS.keys(), key=len, reverse=True))
_DIGIT_WORD_RUN_RE = re.compile(
    rf"(?<!\w)((?:{_DIGIT_TOKEN_ALT})(?:\s+(?:{_DIGIT_TOKEN_ALT})){{2,}})(?!\w)",
    re.IGNORECASE,
)

# Matches "C u s t 102", "C. U. S. T. 102", "cust-102", "cust 102", or "customer id 102"
_CUST_SPACED_RE = re.compile(
    r"\bc[\s.\-]*u[\s.\-]*s[\s.\-]*t[\s.\-]*(\d{3,})\b",
    re.IGNORECASE,
)
_CUST_WORD_RE = re.compile(
    r"\bcustomer\s+(?:id\s+)?(?:is\s+)?(\d{3,})\b",
    re.IGNORECASE,
)

# Matches "o r d 1004", "order 1004", "order number 1004", "ऑर्डर 1004", "ఆర్డర్ 1007"
_ORD_SPACED_RE = re.compile(
    r"\bo[\s.\-]*r[\s.\-]*d[\s.\-]*(\d{4,})\b",
    re.IGNORECASE,
)
_ORD_WORD_RE = re.compile(
    r"(?:order|ऑर्डर|ఆర్డర్)\s+(?:id\s+|number\s+|no\.?\s+|is\s+)?(\d{4,})\b",
    re.IGNORECASE,
)

_CUST_CANON_RE = re.compile(r"\b(CUST\d{3,})\b", re.IGNORECASE)
_ORD_CANON_RE = re.compile(r"\b(ORD\d{4,})\b", re.IGNORECASE)
_LAST4_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")


def _replace_digit_word_run(match: re.Match[str]) -> str:
    words = match.group(1).split()
    return "".join(_DIGIT_WORDS[w.lower()] for w in words if w.lower() in _DIGIT_WORDS)


def normalize_spoken_entities(text: str) -> str:
    """Normalize spoken digit runs and spaced/verbal customer & order IDs from STT output."""
    if not text:
        return text
    normalized = _DIGIT_WORD_RUN_RE.sub(_replace_digit_word_run, text)
    normalized = _CUST_SPACED_RE.sub(lambda m: f"CUST{m.group(1)}", normalized)
    normalized = _CUST_WORD_RE.sub(lambda m: f"CUST{m.group(1)}", normalized)
    normalized = _ORD_SPACED_RE.sub(lambda m: f"ORD{m.group(1)}", normalized)
    normalized = _ORD_WORD_RE.sub(lambda m: f"ORD{m.group(1)}", normalized)
    return normalized


def parse_voice_verification(text: str) -> tuple[str, str] | None:
    """Extract (customer_id, phone_last4) from natural spoken/typed verification text."""
    normalized = normalize_spoken_entities(text)
    cust_match = _CUST_CANON_RE.search(normalized)
    if not cust_match:
        return None
    customer_id = cust_match.group(1).upper()

    # Search for a 4-digit sequence excluding any 4-digit order ID number
    ord_digits = {m.group(1)[3:] for m in _ORD_CANON_RE.finditer(normalized)}
    for digit_match in _LAST4_RE.finditer(normalized):
        candidate = digit_match.group(1)
        if candidate in ord_digits:
            continue
        return customer_id, candidate
    return None
