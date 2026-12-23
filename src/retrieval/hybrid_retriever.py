from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from config.settings import settings
from src.indexing.chroma_store import ChromaChunkStore


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that preserves identifiers like chunk/error codes."""
    return re.findall(r"[a-z0-9_.-]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class HybridRetriever:
    """Combines ChromaDB dense retrieval with BM25 lexical retrieval via RRF."""

    def __init__(
        self,
        store: ChromaChunkStore,
        chunks: list[dict[str, Any]],
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.store = store
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

        self._chunks_by_id: dict[str, dict[str, Any]] = {}
        corpus_ids: list[str] = []
        tokenized_corpus: list[list[str]] = []

        for idx, chunk in enumerate(chunks):
            text = (chunk.get("text") or "").strip()
            if not text:
                continue
            meta = chunk.get("metadata") or {}
            cid = str(meta.get("chunk_id") or f"chunk_{idx}")
            self._chunks_by_id[cid] = {"text": text, "metadata": meta}
            corpus_ids.append(cid)
            tokenized_corpus.append(_tokenize(text))

        self._corpus_ids = corpus_ids
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def from_processed_dir(
        cls,
        store: ChromaChunkStore,
        processed_dir: Path | None = None,
    ) -> "HybridRetriever":
        target_dir = Path(processed_dir) if processed_dir else settings.PROCESSED_DIR
        all_chunks: list[dict[str, Any]] = []
        for path in sorted(target_dir.glob("*.chunks.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                all_chunks.extend(data)
        return cls(store=store, chunks=all_chunks)

    @staticmethod
    def _matches_where(meta: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        return all(meta.get(k) == v for k, v in where.items())

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        # 1. Dense retrieval (ChromaDB)
        dense_res = self.store.query(query, n_results=candidate_k, where=where)
        dense_ids = (dense_res.get("ids") or [[]])[0]
        dense_docs = (dense_res.get("documents") or [[]])[0]
        dense_metas = (dense_res.get("metadatas") or [[]])[0]

        dense_ranks: dict[str, int] = {}
        for rank, (cid, doc, meta) in enumerate(zip(dense_ids, dense_docs, dense_metas), start=1):
            dense_ranks[cid] = rank
            if cid not in self._chunks_by_id:
                self._chunks_by_id[cid] = {"text": doc, "metadata": meta or {}}

        # 2. Sparse retrieval (BM25)
        sparse_ranks: dict[str, int] = {}
        if self._bm25 is not None and self._corpus_ids:
            scores = self._bm25.get_scores(_tokenize(query))
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )
            rank = 0
            for i in ranked_indices:
                if scores[i] <= 0:
                    break
                cid = self._corpus_ids[i]
                meta = self._chunks_by_id[cid]["metadata"]
                if not self._matches_where(meta, where):
                    continue
                rank += 1
                sparse_ranks[cid] = rank
                if rank >= candidate_k:
                    break

        # 3. Reciprocal Rank Fusion
        all_ids = set(dense_ranks) | set(sparse_ranks)
        fused: list[RetrievedChunk] = []
        for cid in all_ids:
            d_rank = dense_ranks.get(cid)
            s_rank = sparse_ranks.get(cid)
            score = 0.0
            if d_rank is not None:
                score += self.dense_weight / (self.rrf_k + d_rank)
            if s_rank is not None:
                score += self.sparse_weight / (self.rrf_k + s_rank)

            record = self._chunks_by_id[cid]
            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=record["text"],
                    metadata=record["metadata"],
                    rrf_score=score,
                    dense_rank=d_rank,
                    sparse_rank=s_rank,
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused[:top_k]