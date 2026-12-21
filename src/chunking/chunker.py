from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from config.settings import settings


@dataclass
class ChunkRecord:
    """Standardized chunk ready for embedding and hybrid vector/keyword indexing."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata,
        }


_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*\|\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def _is_table_separator(line: str) -> bool:
    """Check whether a line is a Markdown table header/body separator row."""
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    cleaned = stripped.replace("|", "").replace("-", "").replace(":", "").strip()
    return cleaned == "" and "-" in stripped


def _split_page_into_blocks(markdown_text: str) -> list[dict[str, str]]:
    """
    Split a page's Markdown into ordered structural blocks:
    - 'table': contiguous Markdown table lines kept together
    - 'heading': a Markdown heading line (# .. ######)
    - 'paragraph': contiguous non-table, non-heading lines
    """
    lines = markdown_text.splitlines()
    blocks: list[dict[str, str]] = []
    para_lines: list[str] = []
    i = 0
    n = len(lines)

    def flush_paragraph() -> None:
        if para_lines:
            text = "\n".join(para_lines).strip()
            if text:
                blocks.append({"type": "paragraph", "text": text})
            para_lines.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Detect start of a Markdown table: row with '|' followed by separator row
        if (
            _TABLE_ROW_RE.match(stripped)
            and i + 1 < n
            and _is_table_separator(lines[i + 1])
        ):
            flush_paragraph()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < n and lines[i].strip() and (
                _TABLE_ROW_RE.match(lines[i].strip()) or _is_table_separator(lines[i])
            ):
                table_lines.append(lines[i])
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines).strip()})
            continue

        # Detect Markdown headings
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            flush_paragraph()
            blocks.append({"type": "heading", "text": stripped})
            i += 1
            continue

        # Blank line separates paragraphs
        if not stripped:
            flush_paragraph()
            i += 1
            continue

        para_lines.append(line)
        i += 1

    flush_paragraph()
    return blocks


def _split_long_prose(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a large prose unit into overlapping pieces at sentence/word boundaries."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            # Prefer breaking at sentence boundary or whitespace within the second half
            window = text[start:end]
            split_pos = max(window.rfind(". "), window.rfind("\n"), window.rfind(" "))
            if split_pos > max_chars // 2:
                end = start + split_pos + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap_chars, start + 1)
        start = next_start

    return chunks


def _build_base_chunk_metadata(
    page_metadata: dict[str, Any],
    chunk_index: int,
    chunk_type: str,
    section_heading: str | None,
) -> dict[str, Any]:
    """Copy page provenance and image references onto each chunk's metadata."""
    source_id = page_metadata.get("source_id", "unknown_source")
    page_number = page_metadata.get("page_number", 0)
    images = list(page_metadata.get("images") or [])

    return {
        "chunk_id": f"{Path(source_id).stem}_p{int(page_number):03d}_c{chunk_index:03d}",
        "chunk_index": chunk_index,
        "chunk_type": chunk_type,
        "source_type": page_metadata.get("source_type", "pdf"),
        "source_id": source_id,
        "source_path": page_metadata.get("source_path", ""),
        "page_number": page_number,
        "total_pages": page_metadata.get("total_pages", 0),
        "loader": page_metadata.get("loader", "pymupdf4llm"),
        "used_ocr": bool(page_metadata.get("used_ocr", False)),
        "has_tables": chunk_type == "table",
        "section_heading": section_heading,
        "images": images,
        "image_count": len(images),
    }


def _merge_small_chunks(
    chunks: list[dict[str, Any]],
    min_chars: int = 250,
    max_chars: int = 1400,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Merge tiny chunks on the same page/source when combined size stays within max_chars."""
    if not chunks:
        return []

    merged: list[dict[str, Any]] = []

    for chunk in chunks:
        c_text = chunk["text"].strip()
        c_meta = chunk["metadata"]

        # Tables always stay as their own chunks
        if c_meta.get("chunk_type") == "table":
            merged.append(chunk)
            continue

        if merged:
            prev = merged[-1]
            prev_meta = prev["metadata"]
            same_page = (
                prev_meta.get("source_id") == c_meta.get("source_id")
                and prev_meta.get("page_number") == c_meta.get("page_number")
                and prev_meta.get("chunk_type") != "table"
            )
            # Merge when either side is tiny: a small chunk after a big one, or a
            # small leftover before the next substantial chunk.
            prev_is_small = len(prev["text"].strip()) < min_chars
            curr_is_small = len(c_text) < min_chars
            combined_len = len(prev["text"]) + 2 + len(c_text)
            if same_page and (curr_is_small or prev_is_small) and combined_len <= max_chars:
                prev["text"] = f"{prev['text']}\n\n{c_text}".strip()
                existing_ids = {img.get("image_id") for img in prev_meta.get("images", [])}
                for img in c_meta.get("images", []):
                    if img.get("image_id") not in existing_ids:
                        prev_meta.setdefault("images", []).append(img)
                        existing_ids.add(img.get("image_id"))
                prev_meta["image_count"] = len(prev_meta.get("images", []))
                # The larger contributor decides which section the merged chunk belongs to
                if len(c_text) > len(prev["text"]) - 2 - len(c_text) and c_meta.get("section_heading"):
                    prev_meta["section_heading"] = c_meta["section_heading"]
                continue

        merged.append(chunk)

    # Re-index chunk_index and chunk_id cleanly after merging
    for idx, item in enumerate(merged):
        source_stem = Path(item["metadata"].get("source_id", "doc")).stem
        page_num = int(item["metadata"].get("page_number") or 0)
        item["metadata"]["chunk_index"] = start_index + idx
        item["metadata"]["chunk_id"] = f"{source_stem}_p{page_num:03d}_c{start_index + idx:03d}"

    return merged


def chunk_page_record(
    page: dict[str, Any],
    max_chars: int = 1400,
    overlap_chars: int = 180,
    min_chunk_chars: int = 250,
    start_chunk_index: int = 0,
) -> list[dict[str, Any]]:
    """
    Convert a single structured page record into structure-aware chunks,
    avoiding unnecessary splits on short/noisy heading lines and merging tiny fragments.
    """
    page_text = (page.get("text") or "").strip()
    page_meta = page.get("metadata") or {}

    if not page_text or page_meta.get("is_empty", False):
        return []

    blocks = _split_page_into_blocks(page_text)
    current_heading: str | None = page_meta.get("section_heading")
    prose_buffer: list[str] = []
    chunks: list[dict[str, Any]] = []
    next_index = start_chunk_index

    def flush_prose_buffer() -> None:
        nonlocal next_index
        if not prose_buffer:
            return
        combined = "\n\n".join(prose_buffer).strip()
        prose_buffer.clear()
        if not combined:
            return

        for piece in _split_long_prose(combined, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                ChunkRecord(
                    text=piece,
                    metadata=_build_base_chunk_metadata(
                        page_metadata=page_meta,
                        chunk_index=next_index,
                        chunk_type="text",
                        section_heading=current_heading,
                    ),
                ).to_dict()
            )
            next_index += 1

    for block in blocks:
        b_type = block["type"]
        b_text = block["text"]

        if b_type == "heading":
            heading_match = _HEADING_RE.match(b_text)
            clean_heading = heading_match.group(2).strip() if heading_match else b_text

            # Only start a new section buffer when the heading looks like a real
            # section title and the current buffer already has substantial prose.
            current_buffer_len = sum(len(x) for x in prose_buffer)
            if len(clean_heading) >= 4 and current_buffer_len >= min_chunk_chars:
                flush_prose_buffer()

            if len(clean_heading) >= 4:
                current_heading = clean_heading

            # Keep short/fragment "##" lines as plain text rather than standalone headings
            if len(clean_heading) < 4:
                prose_buffer.append(clean_heading)
            else:
                prose_buffer.append(b_text)

        elif b_type == "table":
            flush_prose_buffer()
            chunks.append(
                ChunkRecord(
                    text=b_text,
                    metadata=_build_base_chunk_metadata(
                        page_metadata=page_meta,
                        chunk_index=next_index,
                        chunk_type="table",
                        section_heading=current_heading,
                    ),
                ).to_dict()
            )
            next_index += 1

        else:
            candidate = "\n\n".join(prose_buffer + [b_text]).strip()
            if prose_buffer and len(candidate) > max_chars:
                flush_prose_buffer()
            prose_buffer.append(b_text)

    flush_prose_buffer()
    return _merge_small_chunks(
        chunks,
        min_chars=min_chunk_chars,
        max_chars=max_chars,
        start_index=start_chunk_index,
    )


def chunk_pages(
    pages: list[dict[str, Any]],
    max_chars: int = 1200,
    overlap_chars: int = 180,
) -> list[dict[str, Any]]:
    """Chunk a list of structured page records across a document or batch."""
    all_chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for page in pages:
        page_chunks = chunk_page_record(
            page=page,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            start_chunk_index=chunk_counter,
        )
        all_chunks.extend(page_chunks)
        chunk_counter += len(page_chunks)

    return all_chunks


def chunk_pages_json_file(
    pages_json_path: str | Path,
    output_dir: str | Path | None = None,
    max_chars: int = 1200,
    overlap_chars: int = 180,
) -> tuple[list[dict[str, Any]], Path]:
    """Load a `<stem>.pages.json` file, chunk its pages, and save `<stem>.chunks.json`."""
    resolved_input = Path(pages_json_path).resolve()
    if not resolved_input.exists():
        raise FileNotFoundError(f"Pages JSON file not found: {resolved_input}")

    with resolved_input.open("r", encoding="utf-8") as f:
        pages: list[dict[str, Any]] = json.load(f)

    chunks = chunk_pages(pages=pages, max_chars=max_chars, overlap_chars=overlap_chars)

    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else settings.PROCESSED_DIR.resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = resolved_input.name.removesuffix(".pages.json")
    if stem == resolved_input.name:
        stem = resolved_input.stem

    out_file = out_dir / f"{stem}.chunks.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return chunks, out_file