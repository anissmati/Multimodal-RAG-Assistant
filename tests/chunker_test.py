from src.chunking.chunker import chunk_pages_json_file

chunks, out_path = chunk_pages_json_file("data/processed/chap4Complet.pages.json")
print(f"Wrote {len(chunks)} chunks to {out_path}")
print("Chunk types:", {c["metadata"]["chunk_type"] for c in chunks})