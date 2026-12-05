"""Heading-aware Markdown chunking that keeps Markdown tables intact."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Iterable

from .ingest import Document


@dataclass
class Chunk:
    chunk_id: str
    text: str
    doc_id: str
    title: str
    product: str
    effective_date: str
    status: str
    audience: str
    version: str
    source_path: str
    heading: str


def _token_count(text: str) -> int:
    # A stable approximation for chunk sizing; the embedding tokenizer can
    # differ slightly. The max_tokens setting is therefore a practical target.
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|") and line.rstrip().endswith("|")


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Return (kind, block) pairs; contiguous Markdown table lines stay together."""
    lines = markdown.splitlines()
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []
    table: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("text", "\n".join(paragraph).strip()))
            paragraph.clear()

    def flush_table() -> None:
        if table:
            blocks.append(("table", "\n".join(table).strip()))
            table.clear()

    for line in lines:
        if _is_table_line(line):
            flush_paragraph()
            table.append(line)
        else:
            flush_table()
            if not line.strip():
                flush_paragraph()
            elif re.match(r"^\s{0,3}#{1,6}\s+", line):
                flush_paragraph()
                blocks.append(("heading", line.strip()))
            else:
                paragraph.append(line.rstrip())
    flush_paragraph()
    flush_table()
    return blocks


def _split_oversized_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split oversized prose on sentence/word boundaries with token overlap."""
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = start
        while end < len(words) and _token_count(" ".join(words[start:end + 1])) <= max_tokens:
            end += 1
        if end == start:  # single long token/URL
            end += 1
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        overlap = 0
        next_start = end
        while next_start > start and overlap < overlap_tokens:
            next_start -= 1
            overlap = _token_count(" ".join(words[next_start:end]))
        start = max(start + 1, next_start)
    return pieces


def chunk_document(document: Document, target_tokens: int = 400,
                   max_tokens: int = 550, overlap_tokens: int = 40,
                   prepend_title_and_heading: bool = True) -> list[Chunk]:
    """Create chunks carrying the required document metadata."""
    blocks = _blocks(document.text)
    heading_stack: list[tuple[int, str]] = []
    current_heading = ""
    pending: list[tuple[str, str]] = []
    chunks: list[Chunk] = []
    chunk_number = 0

    def prefix() -> str:
        heading = " > ".join(value for _, value in heading_stack)
        if not prepend_title_and_heading:
            return ""
        return f"Document: {document.title}\nHeading: {heading or 'Overview'}\n\n"

    def emit(block_text: str, heading: str) -> None:
        nonlocal chunk_number
        full_text = prefix() + block_text if prepend_title_and_heading else block_text
        chunk_number += 1
        chunks.append(Chunk(
            chunk_id=f"{document.doc_id}::chunk-{chunk_number:04d}",
            text=full_text,
            doc_id=document.doc_id,
            title=document.title,
            product=document.product,
            effective_date=document.effective_date,
            status=document.status,
            audience=document.audience,
            version=document.version,
            source_path=document.source_path,
            heading=heading or "Overview",
        ))

    def flush_pending() -> None:
        nonlocal pending
        if not pending:
            return
        current_prefix = prefix()
        heading = " > ".join(value for _, value in heading_stack)
        combined = "\n\n".join(text for _, text in pending if text.strip())
        # Tables are never split. If a table makes the chunk exceed max_tokens,
        # it is emitted as its own complete chunk.
        if any(kind == "table" for kind, _ in pending):
            text_blocks = [text for kind, text in pending if kind == "text"]
            table_blocks = [text for kind, text in pending if kind == "table"]
            for table_text in table_blocks:
                if text_blocks:
                    emit("\n\n".join(text_blocks), heading)
                    text_blocks = []
                emit(table_text, heading)
            if text_blocks:
                emit("\n\n".join(text_blocks), heading)
        else:
            body = combined
            if _token_count(current_prefix + body) <= max_tokens:
                emit(body, heading)
            else:
                for part in _split_oversized_text(
                    body, max(1, max_tokens - _token_count(current_prefix)), overlap_tokens
                ):
                    emit(part, heading)
        pending = []

    for kind, block in blocks:
        if kind == "heading":
            flush_pending()
            match = re.match(r"^(#{1,6})\s+(.*)$", block)
            level, title = len(match.group(1)), match.group(2).strip()
            heading_stack = [(lvl, name) for lvl, name in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_heading = title
            continue

        candidate = "\n\n".join([text for _, text in pending] + [block])
        candidate_size = _token_count(prefix() + candidate)
        if pending and candidate_size > target_tokens:
            flush_pending()
        # An intact table is stored as one block regardless of its length.
        pending.append((kind, block))

    flush_pending()
    return chunks


def chunk_documents(documents: Iterable[Document], **kwargs) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for document in documents:
        all_chunks.extend(chunk_document(document, **kwargs))
    return all_chunks


def chunks_as_dicts(chunks: Iterable[Chunk]) -> list[dict]:
    return [asdict(chunk) for chunk in chunks]
