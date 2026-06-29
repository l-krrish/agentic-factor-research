"""Document ingestion: PDF -> text -> chunks."""

from __future__ import annotations

from afr.ingest.chunker import Chunk, chunk_text
from afr.ingest.pdf_loader import load_pdf_text, load_text

__all__ = ["Chunk", "chunk_text", "load_pdf_text", "load_text"]
