from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf4llm

@dataclass
class ExtractedPage:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata,
        }

def _detect_tables_in_markdown(markdown_text: str) -> bool:
    lines = [line.strip() for line in markdown_text.splitlines() if line.strip()]
    for idx in range(len(lines) - 1):
        if "|" in lines[idx] and set(lines[idx + 1].replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            if "-" in lines[idx + 1]:
                return True
    return False

def _extract_first_heading(markdown_text: str) -> str | None:
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None
    return None

def extract_pdf_markdown_pages(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract a PDF into structured page records with Markdown text and metadata."""
    resolved_path = Path(pdf_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"PDF file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"Expected a file path, got directory: {resolved_path}")

    raw_chunks: list[dict[str, Any]] = pymupdf4llm.to_markdown(
        str(resolved_path),
        page_chunks=True,
    )
    total_pages = len(raw_chunks)
    structured_pages: list[dict[str, Any]] = []

    for index, chunk in enumerate(raw_chunks):
        raw_text = chunk.get("text", "")
        clean_text = raw_text.strip()
        page_number = index + 1

        page_record = ExtractedPage(
            text=clean_text,
            metadata={
                "source_type": "pdf",
                "source_id": resolved_path.name,
                "source_path": str(resolved_path),
                "page_number": page_number,
                "total_pages": total_pages,
                "loader": "pymupdf4llm",
                "is_empty": len(clean_text) == 0,
                "has_tables": _detect_tables_in_markdown(clean_text),
                "section_heading": _extract_first_heading(clean_text),
            },
        )
        structured_pages.append(page_record.to_dict())

    return structured_pages