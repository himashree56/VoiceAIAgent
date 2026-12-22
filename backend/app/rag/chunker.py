from __future__ import annotations

from dataclasses import dataclass
import re

from backend.app.rag.loader import PolicyDocument


@dataclass(frozen=True)
class PolicyChunk:
    """Self-contained policy text chunk with source attribution metadata."""

    chunk_id: str
    doc_id: str
    category: str
    section: str
    version: str
    effective_date: str
    text: str


_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def _split_sections(doc: PolicyDocument) -> list[tuple[str, str]]:
    """Split Markdown content into (section_title, section_body) pairs."""
    matches = list(_HEADING_RE.finditer(doc.content))
    if not matches:
        clean_body = re.sub(r"^#\s+.+\r?\n*", "", doc.content).strip()
        return [(doc.title, clean_body)] if clean_body else []

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        section_title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(doc.content)
        body = " ".join(doc.content[start:end].split())
        if body:
            sections.append((section_title, body))
    return sections


def _window_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    windows: list[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            last_space = text.rfind(" ", start + step // 2, end)
            if last_space > start:
                end = last_space
        slice_text = text[start:end].strip()
        if slice_text:
            windows.append(slice_text)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return windows


def chunk_document(
    doc: PolicyDocument,
    *,
    max_chars: int = 420,
    overlap: int = 60,
) -> list[PolicyChunk]:
    """Split a PolicyDocument into heading-aware overlapping chunks."""
    chunks: list[PolicyChunk] = []
    sections = _split_sections(doc)

    chunk_num = 1
    for section_title, body in sections:
        for part in _window_text(body, max_chars=max_chars, overlap=overlap):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{doc.doc_id}-C{chunk_num:02d}",
                    doc_id=doc.doc_id,
                    category=doc.category,
                    section=section_title,
                    version=doc.version,
                    effective_date=doc.effective_date,
                    text=f"{doc.title} - {section_title}: {part}",
                )
            )
            chunk_num += 1

    return chunks


def chunk_documents(
    docs: list[PolicyDocument],
    *,
    max_chars: int = 420,
    overlap: int = 60,
) -> list[PolicyChunk]:
    """Chunk a collection of PolicyDocuments deterministically."""
    all_chunks: list[PolicyChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, max_chars=max_chars, overlap=overlap))
    return all_chunks
