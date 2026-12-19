from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf4llm

import json
import logging
from typing import Any

from config.settings import settings

logger = logging.getLogger(__name__)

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

def _build_output_path(pdf_path: Path, output_dir: Path) -> Path:
    """Create a deterministic JSON output path for a processed PDF."""
    return output_dir / f"{pdf_path.stem}.pages.json"


def save_structured_pages(
    pages: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save extracted structured page records to a JSON file."""
    target_path = Path(output_path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with target_path.open("w", encoding="utf-8") as file_obj:
        json.dump(pages, file_obj, ensure_ascii=False, indent=2)

    return target_path


def load_pdf_and_save(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Extract a single PDF into structured page records and save them to JSON."""
    resolved_pdf = Path(pdf_path).resolve()
    resolved_out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else settings.PROCESSED_DIR.resolve()
    )

    pages = extract_pdf_markdown_pages(resolved_pdf)
    output_file = save_structured_pages(
        pages=pages,
        output_path=_build_output_path(resolved_pdf, resolved_out_dir),
    )
    return pages, output_file


def load_all_pdfs_from_dir(
    raw_pdf_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    skip_empty_pages: bool = False,
) -> dict[str, Any]:
    """Batch-process all PDFs in raw_pdf_dir and save structured JSON outputs."""
    settings.ensure_directories()

    source_dir = (
        Path(raw_pdf_dir).resolve()
        if raw_pdf_dir is not None
        else settings.RAW_PDF_DIR.resolve()
    )
    target_dir = (
        Path(processed_dir).resolve()
        if processed_dir is not None
        else settings.PROCESSED_DIR.resolve()
    )

    if not source_dir.exists():
        raise FileNotFoundError(f"Raw PDF directory does not exist: {source_dir}")

    pdf_files = sorted(source_dir.glob("*.pdf"))
    all_pages: list[dict[str, Any]] = []
    saved_files: list[Path] = []
    failed_files: list[dict[str, str]] = []

    for pdf_file in pdf_files:
        try:
            pages = extract_pdf_markdown_pages(pdf_file)
            if skip_empty_pages:
                pages = [p for p in pages if not p["metadata"].get("is_empty", False)]

            output_file = save_structured_pages(
                pages=pages,
                output_path=_build_output_path(pdf_file, target_dir),
            )
            all_pages.extend(pages)
            saved_files.append(output_file)
            logger.info("Processed %s (%d pages) -> %s", pdf_file.name, len(pages), output_file)
        except Exception as exc:
            logger.error("Failed to process %s: %s", pdf_file.name, exc)
            failed_files.append({"file": pdf_file.name, "error": str(exc)})

    return {
        "total_pdfs_found": len(pdf_files),
        "processed_count": len(saved_files),
        "failed_count": len(failed_files),
        "total_pages": len(all_pages),
        "pages": all_pages,
        "saved_files": [str(path) for path in saved_files],
        "failed_files": failed_files,
    }