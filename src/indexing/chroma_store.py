from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import chromadb

from config.settings import settings
from src.indexing.embedding import GeminiEmbedder


def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """
    Convert chunk metadata into flat scalar values that ChromaDB accepts cleanly.
    """
    clean: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, list):
            # Store lists (such as `images`) as a JSON string for safe filtering/inspection
            clean[f"{key}_json"] = json.dumps(value, ensure_ascii=False)
        else:
            clean[key] = str(value)
    return clean


class ChromaChunkStore:
    """Persistent ChromaDB wrapper for storing and querying document chunks."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "rag_chunks",
        embedder: GeminiEmbedder | None = None,
    ) -> None:
        resolved_dir = Path(persist_dir) if persist_dir else settings.DATA_DIR / "chroma_db"
        resolved_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(resolved_dir))
        self.embedder = embedder or GeminiEmbedder()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[dict[str, Any]], batch_size: int = 64) -> int:
        """Embed and upsert chunk dicts (`text` + `metadata`) into ChromaDB."""
        valid_chunks = [c for c in chunks if (c.get("text") or "").strip()]
        if not valid_chunks:
            return 0

        total_upserted = 0
        for i in range(0, len(valid_chunks), batch_size):
            batch = valid_chunks[i : i + batch_size]
            texts = [c["text"] for c in batch]
            metadatas = [_sanitize_metadata(c.get("metadata") or {}) for c in batch]
            ids = [
                str((c.get("metadata") or {}).get("chunk_id") or f"chunk_{i + idx}")
                for idx, c in enumerate(batch)
            ]
            embeddings = self.embedder.embed_documents(texts, batch_size=batch_size)

            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            total_upserted += len(batch)

        return total_upserted

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run semantic similarity search with optional metadata filters."""
        query_embedding = self.embedder.embed_query(query_text)
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
