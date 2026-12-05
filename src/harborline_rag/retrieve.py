"""Milestone 4 - Retrieve: metadata filter -> hybrid search -> rerank.

Pipeline for each query:
  1. Hard metadata mask: only status in allowed_status and audience not blocked are scored.
     (This is what keeps the archived 2024 fee schedule out, regardless of the prompt.)
  2. Vector search and BM25 keyword search, each over the masked chunks.
  3. Reciprocal Rank Fusion merges the two ranked lists.
  4. A reranker rescores the merged candidates; the top rerank_top_n are returned.

The reranker's score (0..1) is what min_retrieval_score gates on. Scores from different
reranker backends are NOT comparable, so recalibrate the threshold if you switch backends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .chunking import Chunk
from .config import AppConfig
from .embedder import Embedder
from .index import HybridIndex
from .text import tokenize


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float        # reranker score, 0..1
    rrf_score: float    # fused vector+keyword score (for debugging)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: tuple[RetrievedChunk, ...]
    candidates: int

    @property
    def top_score(self) -> float:
        return self.chunks[0].score if self.chunks else 0.0


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LexicalReranker:
    """IDF-weighted share of the query's terms that appear in the chunk (0..1).
    A term missing from the whole corpus counts as maximally rare, so a question about
    something the knowledge base never mentions scores low."""

    def __init__(self, chunks: Sequence[Chunk]):
        self._n = len(chunks)
        self._df: dict[str, int] = {}
        for c in chunks:
            for t in set(tokenize(c.text)):
                self._df[t] = self._df.get(t, 0) + 1

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        terms = set(tokenize(query))
        if not terms:
            return [0.0 for _ in texts]
        total = sum(self._idf(t) for t in terms)
        out = []
        for text in texts:
            toks = set(tokenize(text))
            hit = sum(self._idf(t) for t in terms if t in toks)
            out.append(hit / total if total else 0.0)
        return out


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -r requirements-ml.txt "
                "or set rerank.backend: lexical in config/settings.yaml"
            ) from exc
        self._model = CrossEncoder(model_name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        logits = self._model.predict([(query, t) for t in texts])
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]


def build_reranker(cfg: AppConfig, index: HybridIndex) -> Reranker:
    if cfg.rerank.backend == "lexical":
        return LexicalReranker(index.chunks)
    return CrossEncoderReranker(cfg.env.rerank_model)


class Retriever:
    def __init__(self, cfg: AppConfig, index: HybridIndex, embedder: Embedder, reranker: Reranker):
        self.cfg, self.index, self.embedder, self.reranker = cfg, index, embedder, reranker

    def retrieve(self, query: str) -> RetrievalResult:
        r = self.cfg.retrieval
        mask = self.index.allowed_mask(r.allowed_status, r.blocked_audience)
        vec_hits = self.index.vector_search(self.embedder.embed_query(query), r.vector_top_k, mask)
        kw_hits = self.index.keyword_search(query, r.keyword_top_k, mask)

        fused: dict[int, float] = {}
        for hits in (vec_hits, kw_hits):
            for rank, (idx, _) in enumerate(hits, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (r.rrf_k + rank)

        pool = max(r.vector_top_k, r.keyword_top_k)
        candidates = sorted(fused, key=lambda i: -fused[i])[:pool]
        if not candidates:
            return RetrievalResult(query, (), 0)

        scores = self.reranker.score(query, [self.index.chunks[i].text for i in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda p: (-p[1], -fused[p[0]]))[: r.rerank_top_n]
        chunks = tuple(RetrievedChunk(self.index.chunks[i], float(s), fused[i]) for i, s in ranked)
        return RetrievalResult(query, chunks, len(candidates))
