"""Extract text from finance papers (PDF) using PyMuPDF, with a plaintext path."""

from __future__ import annotations

from pathlib import Path

from afr.logging_utils import get_logger

log = get_logger(__name__)


def load_pdf_text(path: str | Path) -> str:
    """Extract text from a PDF. Falls back gracefully if PyMuPDF is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        import fitz  # PyMuPDF
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PyMuPDF is required to read PDFs. Install with: pip install pymupdf"
        ) from e

    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    text = "\n".join(parts)
    log.info("Extracted %d chars from %d pages of %s", len(text), len(parts), path.name)
    return text


def load_text(path: str | Path) -> str:
    """Load a document by extension: .pdf via PyMuPDF, else read as UTF-8 text."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return load_pdf_text(path)
    return path.read_text(encoding="utf-8", errors="ignore")
