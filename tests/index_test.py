import json
from pathlib import Path
from config.settings import settings
from src.indexing.chroma_store import ChromaChunkStore


def main() -> None:
    chunk_files = sorted(settings.PROCESSED_DIR.glob("*.chunks.json"))
    if not chunk_files:
        print("No *.chunks.json files found in data/processed/")
        return

    store = ChromaChunkStore()
    for path in chunk_files:
        chunks = json.loads(Path(path).read_text(encoding="utf-8"))
        count = store.upsert_chunks(chunks)
        print(f"Upserted {count} chunks from {path.name}")

    results = store.query("main method and architecture overview", n_results=3)
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"\n--- chunk_id={meta.get('chunk_id')} | page={meta.get('page_number')} | dist={dist:.4f} ---")
        print(doc[:240].replace("\n", " "))


if __name__ == "__main__":
    main()
