from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class PolicyDocument:
    """Structured policy or FAQ document loaded from the knowledge base."""

    doc_id: str
    category: str
    version: str
    effective_date: str
    title: str
    content: str
    source_path: str


_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", re.DOTALL)


def _parse_frontmatter(raw_text: str, file_path: Path) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(raw_text.strip())
    if not match:
        raise ValueError(f"Policy document '{file_path.name}' is missing YAML frontmatter.")

    header_block, body = match.group(1), match.group(2).strip()
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        cleaned = line.strip()
        if not cleaned or ":" not in cleaned:
            continue
        key, value = cleaned.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")

    for required_key in ("doc_id", "category"):
        if not meta.get(required_key):
            raise ValueError(
                f"Policy document '{file_path.name}' is missing required frontmatter key '{required_key}'."
            )

    return meta, body


def _extract_title(body: str, fallback: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def load_policy_documents(kb_dir: Path) -> list[PolicyDocument]:
    """Load, validate, and deduplicate Markdown policy documents by doc_id."""
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    by_doc_id: dict[str, PolicyDocument] = {}
    for md_path in sorted(kb_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw, md_path)
        doc = PolicyDocument(
            doc_id=meta["doc_id"],
            category=meta["category"],
            version=meta.get("version", "1.0"),
            effective_date=meta.get("effective_date", "1970-01-01"),
            title=_extract_title(body, md_path.stem),
            content=body,
            source_path=md_path.name,
        )

        existing = by_doc_id.get(doc.doc_id)
        if existing is None or (doc.version, doc.effective_date) >= (
            existing.version,
            existing.effective_date,
        ):
            by_doc_id[doc.doc_id] = doc

    return [by_doc_id[key] for key in sorted(by_doc_id.keys())]
