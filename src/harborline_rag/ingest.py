"""Load Markdown knowledge-base files and validate YAML front matter."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import frontmatter
import yaml


class MetadataValidationError(ValueError):
    """Raised when a knowledge-base document lacks required metadata."""


@dataclass
class Document:
    """A parsed source document."""

    doc_id: str
    title: str
    product: str
    effective_date: str
    status: str
    audience: str
    version: str
    text: str
    source_path: str
    metadata: dict[str, Any]


def _as_string(value: Any, field: str, path: Path) -> str:
    if value is None or not str(value).strip():
        raise MetadataValidationError(
            f"{path}: required metadata '{field}' is missing or empty"
        )
    return str(value).strip()


def parse_document(path: str | Path,
                   required_metadata: tuple[str, ...] | list[str] | None = None) -> Document:
    """Parse one Markdown file and validate its front matter."""
    path = Path(path)
    post = frontmatter.load(path)
    metadata = dict(post.metadata)
    required = list(required_metadata or (
        "doc_id", "title", "product", "effective_date", "status", "audience"
    ))

    missing = [
        key for key in required
        if key not in metadata or metadata[key] is None or not str(metadata[key]).strip()
    ]
    if missing:
        raise MetadataValidationError(
            f"{path}: missing required metadata: {', '.join(missing)}"
        )

    # The project metadata contract is explicit; fail early if a required field
    # is configured but the Document model does not carry it.
    supported = {"doc_id", "title", "product", "effective_date", "status", "audience"}
    unsupported = set(required) - supported
    if unsupported:
        raise MetadataValidationError(
            f"Unsupported required metadata fields: {', '.join(sorted(unsupported))}"
        )

    return Document(
        doc_id=_as_string(metadata["doc_id"], "doc_id", path),
        title=_as_string(metadata["title"], "title", path),
        product=_as_string(metadata["product"], "product", path),
        effective_date=_as_string(metadata["effective_date"], "effective_date", path),
        status=_as_string(metadata["status"], "status", path).lower(),
        audience=_as_string(metadata["audience"], "audience", path).lower(),
        text=post.content.strip(),
        source_path=str(path),
        metadata=metadata,
    )


def load_documents(source_dir: str | Path = "data/raw",
                   required_metadata: tuple[str, ...] | list[str] | None = None,
                   expected_count: int | None = 9) -> list[Document]:
    """Load all .md files in a directory; reject empty or unexpected KBs."""
    source_dir = Path(source_dir)
    paths = sorted(source_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown documents found in {source_dir}")

    documents = [parse_document(path, required_metadata) for path in paths]

    ids = [doc.doc_id for doc in documents]
    duplicates = sorted({doc_id for doc_id in ids if ids.count(doc_id) > 1})
    if duplicates:
        raise MetadataValidationError(
            f"Duplicate doc_id values: {', '.join(duplicates)}"
        )

    if expected_count is not None and len(documents) != expected_count:
        raise ValueError(
            f"Expected {expected_count} Markdown documents, found {len(documents)} "
            f"in {source_dir}"
        )
    return documents


def load_settings(path: str | Path = "config/settings.yaml") -> dict:
    """Small settings loader used by the command-line entry point."""
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


if __name__ == "__main__":
    settings = load_settings()
    ingest_cfg = settings.get("ingest", {})
    docs = load_documents(
        ingest_cfg.get("source_dir", "data/raw"),
        ingest_cfg.get("required_metadata"),
        expected_count=9,
    )
    print(f"Loaded {len(docs)} documents")
    for doc in docs:
        print(f"- {doc.doc_id}: {doc.title} [{doc.status}]")
