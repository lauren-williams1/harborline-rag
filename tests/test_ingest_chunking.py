from pathlib import Path

import pytest

from harborline_rag.ingest import MetadataValidationError, load_documents, parse_document
from harborline_rag.chunking import chunk_document


def test_missing_required_metadata_raises(tmp_path: Path):
    path = tmp_path / "bad.md"
    path.write_text("---\ndoc_id: x\ntitle: Missing fields\n---\nBody", encoding="utf-8")
    with pytest.raises(MetadataValidationError):
        parse_document(path)


def test_table_is_not_split(tmp_path: Path):
    path = tmp_path / "doc.md"
    path.write_text(
        "---\n"
        "doc_id: d1\n"
        "title: Fees\n"
        "product: checking\n"
        "effective_date: 2026-01-01\n"
        "status: current\n"
        "audience: public\n"
        "version: v1\n"
        "---\n"
        "# Fees\nIntro paragraph.\n\n"
        "| Tier | Fee |\n|---|---|\n| A | $1 |\n| B | $2 |\n",
        encoding="utf-8",
    )
    doc = parse_document(path)
    chunks = chunk_document(doc, target_tokens=5, max_tokens=8, overlap_tokens=2)
    table_chunks = [c for c in chunks if "| Tier | Fee |" in c.text]
    assert len(table_chunks) == 1
    assert "| B | $2 |" in table_chunks[0].text
    assert table_chunks[0].doc_id == "d1"
