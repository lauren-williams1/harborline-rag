"""Build a persistent Chroma vector index and a companion BM25 keyword index."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import chromadb
import yaml
from sentence_transformers import SentenceTransformer

from .chunking import Chunk, chunk_documents
from .ingest import load_documents


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(
    chunks: Iterable[Chunk],
    index_dir: str | Path = "data/index",
    collection_name: str = "harborline_kb",
    embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 64,
) -> dict:
    """Persist vectors in Chroma and tokenized documents for BM25 retrieval."""
    chunks = list(chunks)
    if not chunks:
        raise ValueError("Cannot build an index with zero chunks")

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(embedding_model_name)
    client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
    # Rebuild deterministically rather than append stale vectors on reruns.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    keyword_documents: list[dict] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        metadatas = [{
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "product": chunk.product,
            "effective_date": chunk.effective_date,
            "status": chunk.status,
            "audience": chunk.audience,
            "source_path": chunk.source_path,
            "heading": chunk.heading,
            "version": chunk.version,
        } for chunk in batch]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        keyword_documents.extend({
            "chunk_id": chunk.chunk_id,
            "tokens": tokenize(chunk.text),
            "text": chunk.text,
            "metadata": metadata,
        } for chunk, metadata in zip(batch, metadatas))

    keyword_path = index_dir / "keyword_index.json"
    keyword_path.write_text(
        json.dumps(keyword_documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "collection_name": collection_name,
        "embedding_model": embedding_model_name,
        "chunk_count": len(chunks),
        "document_count": len({chunk.doc_id for chunk in chunks}),
        "keyword_index": str(keyword_path),
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def build_from_settings(settings_path: str | Path = "config/settings.yaml") -> dict:
    settings = yaml.safe_load(Path(settings_path).read_text(encoding="utf-8"))
    ingest_cfg = settings.get("ingest", {})
    chunk_cfg = settings.get("chunking", {})
    index_cfg = settings.get("index", {})

    docs = load_documents(
        source_dir=ingest_cfg.get("source_dir", "data/raw"),
        required_metadata=ingest_cfg.get(
            "required_metadata",
            ["doc_id", "title", "product", "effective_date", "status", "audience"],
        ),
        expected_count=9,
    )
    chunks = chunk_documents(
        docs,
        target_tokens=chunk_cfg.get("target_tokens", 400),
        max_tokens=chunk_cfg.get("max_tokens", 550),
        overlap_tokens=chunk_cfg.get("overlap_tokens", 40),
        prepend_title_and_heading=chunk_cfg.get("prepend_title_and_heading", True),
    )
    return build_index(
        chunks,
        index_dir=index_cfg.get("directory", "data/index"),
        collection_name=index_cfg.get("collection_name", "harborline_kb"),
        embedding_model_name=index_cfg.get(
            "embedding_model", "BAAI/bge-small-en-v1.5"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", default="config/settings.yaml")
    args = parser.parse_args()
    print(json.dumps(build_from_settings(args.settings), indent=2))
