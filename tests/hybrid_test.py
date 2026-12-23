from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config.settings import settings
from src.indexing.chroma_store import ChromaChunkStore
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk


def load_all_chunks(processed_dir: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted(processed_dir.glob("*.chunks.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            chunks.extend(data)
    return chunks


def print_hits(title: str, hits: list[RetrievedChunk]) -> None:
    print(f"\n=== {title} ({len(hits)} hits) ===")
    if not hits:
        print("  (no results)")
        return
    for i, hit in enumerate(hits, start=1):
        meta = hit.metadata or {}
        source_id = meta.get("source_id", "unknown")
        page = meta.get("page_number", "?")
        ctype = meta.get("chunk_type", "text")
        preview = " ".join(hit.text.split())[:200]
        print(
            f"{i}. id={hit.chunk_id} | rrf={hit.rrf_score:.4f} "
            f"| dense_rank={hit.dense_rank} | sparse_rank={hit.sparse_rank} "
            f"| src={source_id} p.{page} ({ctype})"
        )
        print(f"   {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for HybridRetriever (Chroma + BM25 + RRF).")
    parser.add_argument(
        "--upsert",
        action="store_true",
        help="Upsert *.chunks.json into ChromaDB before running queries.",
    )
    parser.add_argument(
        "--source-id",
        type=str,
        default=None,
        help="Optional source_id for the filtered query test (auto-detected if omitted).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    args = parser.parse_args()

    processed_dir = Path(settings.PROCESSED_DIR)
    chunk_files = sorted(processed_dir.glob("*.chunks.json"))
    if not chunk_files:
        print(f"No *.chunks.json files found in {processed_dir}")
        return

    chunks = load_all_chunks(processed_dir)
    print(f"Loaded {len(chunks)} chunks across {len(chunk_files)} file(s).")

    store = ChromaChunkStore()
    if args.upsert:
        upserted = store.upsert_chunks(chunks)
        print(f"Upserted {upserted} chunks into ChromaDB.")

    retriever = HybridRetriever(store=store, chunks=chunks)

    # 1. Conceptual / semantic query
    conceptual_hits = retriever.search(
        query="how does the model architecture handle sequence dependencies",
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )
    print_hits("Conceptual Query", conceptual_hits)

    # 2. Exact term / acronym / identifier query (tests BM25 rescue)
    lexical_hits = retriever.search(
        query="BLEU multi-head attention",
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )
    print_hits("Lexical / Exact-Term Query", lexical_hits)

    # 3. Metadata-filtered query
    source_id = args.source_id
    if not source_id:
        for c in chunks:
            sid = (c.get("metadata") or {}).get("source_id")
            if sid:
                source_id = str(sid)
                break

    if source_id:
        filtered_hits = retriever.search(
            query="experimental results and tables",
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            where={"source_id": source_id},
        )
        print_hits(f"Filtered Query (source_id={source_id})", filtered_hits)
    else:
        print("\n=== Filtered Query skipped (no source_id found in chunk metadata) ===")


if __name__ == "__main__":
    main()