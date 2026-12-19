from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

import json
import logging
from typing import Any

try:
    import pytesseract
    from PIL import Image
    import io

    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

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


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run OCR on raw image bytes if pytesseract is available."""
    if not HAS_TESSERACT:
        return ""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def extract_page_images_and_ocr(
    pdf_path: str | Path,
    page_number: int,
    existing_text: str,
    images_root_dir: str | Path,
    min_text_chars: int = 40,
    run_image_ocr: bool = False,
) -> tuple[str, bool, list[dict[str, Any]]]:
    """
    Extract embedded images for a 1-indexed page, save them to disk,
    and run page-level OCR if existing_text is too short/unclear.
    Returns: (final_text, used_ocr, saved_images_metadata)
    """
    resolved_pdf = Path(pdf_path).resolve()
    images_root = Path(images_root_dir).resolve()
    page_image_dir = images_root / resolved_pdf.stem

    doc = fitz.open(str(resolved_pdf))
    used_ocr = False
    final_text = existing_text.strip()
    saved_images: list[dict[str, Any]] = []

    try:
        page = doc[page_number - 1]
        image_list = page.get_images(full=True)

        if image_list:
            page_image_dir.mkdir(parents=True, exist_ok=True)

        for img_idx, img_info in enumerate(image_list, start=1):
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            ext = base_image.get("ext", "png")
            img_bytes = base_image["image"]

            image_id = f"page_{page_number:02d}_img_{img_idx:02d}"
            out_file = page_image_dir / f"{image_id}.{ext}"
            out_file.write_bytes(img_bytes)

            img_ocr_text = _ocr_image_bytes(img_bytes) if run_image_ocr else ""
            # Use relative path from processed directory
            try:
                rel_path = out_file.relative_to(settings.PROCESSED_DIR)
            except ValueError:
                rel_path = out_file.relative_to(images_root.parent) if images_root.parent in out_file.parents else out_file

            saved_images.append(
                {
                    "image_id": image_id,
                    "file_path": str(out_file),
                    "relative_path": str(rel_path),
                    "ocr_text": img_ocr_text,
                }
            )

        # Fallback OCR when page text is missing or very short (scanned/unclear PDF)
        if len(final_text) < min_text_chars and HAS_TESSERACT:
            pix = page.get_pixmap(dpi=200)
            ocr_text = _ocr_image_bytes(pix.tobytes("png"))
            if ocr_text:
                final_text = ocr_text
                used_ocr = True
    finally:
        doc.close()

    return final_text, used_ocr, saved_images


def _page_to_markdown(page: fitz.Page) -> str:
    """Convert a PDF page to markdown-like text using native PyMuPDF."""
    # Get text blocks with position info
    blocks = page.get_text("blocks")

    markdown_parts = []
    for block in blocks:
        # block format: (x0, y0, x1, y1, text, block_no, block_type)
        if block[6] == 0:  # text block
            text = block[4].strip()
            if text:
                # Simple heuristic: if text is short and looks like a heading
                lines = text.split('\n')
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    # Detect headings (all caps, short, or ending with colon)
                    if (len(line) < 80 and (line.isupper() or line.endswith(':'))) or \
                       (len(line) < 50 and line[0].isupper() and line.count(' ') < 5):
                        markdown_parts.append(f"## {line}")
                    else:
                        markdown_parts.append(line)

    return "\n\n".join(markdown_parts)


def extract_pdf_markdown_pages(
    pdf_path: str | Path,
    images_root_dir: str | Path | None = None,
    run_image_ocr: bool = False,
    min_text_chars: int = 40,
) -> list[dict[str, Any]]:
    """Extract a PDF into structured page records with Markdown text, metadata, and OCR fallback."""
    resolved_path = Path(pdf_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"PDF file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"Expected a file path, got directory: {resolved_path}")

    # Default images directory to processed/images if not provided
    if images_root_dir is None:
        images_root_dir = settings.PROCESSED_DIR / "images"

    doc = fitz.open(str(resolved_path))
    total_pages = len(doc)
    structured_pages: list[dict[str, Any]] = []

    try:
        for index in range(total_pages):
            page = doc[index]
            page_number = index + 1

            # Extract text as markdown using native PyMuPDF
            raw_text = _page_to_markdown(page)
            clean_text = raw_text.strip()

            # Extract images and run OCR if needed
            final_text, used_ocr, saved_images = extract_page_images_and_ocr(
                pdf_path=resolved_path,
                page_number=page_number,
                existing_text=clean_text,
                images_root_dir=images_root_dir,
                min_text_chars=min_text_chars,
                run_image_ocr=run_image_ocr,
            )

            page_record = ExtractedPage(
                text=final_text,
                metadata={
                    "source_type": "pdf",
                    "source_id": resolved_path.name,
                    "source_path": str(resolved_path),
                    "page_number": page_number,
                    "total_pages": total_pages,
                    "loader": "pymupdf",
                    "is_empty": len(final_text) == 0,
                    "has_tables": _detect_tables_in_markdown(final_text),
                    "section_heading": _extract_first_heading(final_text),
                    "used_ocr": used_ocr,
                    "images": saved_images,
                },
            )
            structured_pages.append(page_record.to_dict())
    finally:
        doc.close()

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
    images_root_dir: str | Path | None = None,
    run_image_ocr: bool = False,
    min_text_chars: int = 40,
) -> tuple[list[dict[str, Any]], Path]:
    """Extract a single PDF into structured page records and save them to JSON."""
    resolved_pdf = Path(pdf_path).resolve()
    resolved_out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else settings.PROCESSED_DIR.resolve()
    )

    pages = extract_pdf_markdown_pages(
        resolved_pdf,
        images_root_dir=images_root_dir,
        run_image_ocr=run_image_ocr,
        min_text_chars=min_text_chars,
    )
    output_file = save_structured_pages(
        pages=pages,
        output_path=_build_output_path(resolved_pdf, resolved_out_dir),
    )
    return pages, output_file


def load_all_pdfs_from_dir(
    raw_pdf_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    skip_empty_pages: bool = False,
    images_root_dir: str | Path | None = None,
    run_image_ocr: bool = False,
    min_text_chars: int = 40,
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
            pages = extract_pdf_markdown_pages(
                pdf_file,
                images_root_dir=images_root_dir,
                run_image_ocr=run_image_ocr,
                min_text_chars=min_text_chars,
            )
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