"""Split document text into overlapping chunks for embedding/retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    index: int
    start_char: int
    end_char: int

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.text)


def _normalize(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Greedy paragraph-aware chunking with character overlap.

    Paragraphs are accumulated until ``chunk_size`` is exceeded; consecutive
    chunks share ``overlap`` characters so factor definitions split across a
    boundary remain retrievable.
    """
    text = _normalize(text)
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    cursor = 0
    start_char = 0

    def _flush(buf_text: str, start: int) -> None:
        if buf_text.strip():
            chunks.append(
                Chunk(
                    text=buf_text.strip(),
                    index=len(chunks),
                    start_char=start,
                    end_char=start + len(buf_text),
                )
            )

    for para in paragraphs:
        if buf and len(buf) + len(para) + 2 > chunk_size:
            _flush(buf, start_char)
            tail = buf[-overlap:] if overlap > 0 else ""
            start_char = cursor - len(tail)
            buf = (tail + "\n\n" + para) if tail else para
        else:
            buf = (buf + "\n\n" + para) if buf else para
        cursor += len(para) + 2

    _flush(buf, start_char)

    # Long single paragraphs: hard-split anything still oversized.
    final: list[Chunk] = []
    for ch in chunks:
        if len(ch.text) <= chunk_size * 1.5:
            ch.index = len(final)
            final.append(ch)
            continue
        step = chunk_size - overlap
        for s in range(0, len(ch.text), step):
            piece = ch.text[s : s + chunk_size]
            if piece.strip():
                final.append(
                    Chunk(piece.strip(), len(final), ch.start_char + s, ch.start_char + s + len(piece))
                )
    return final
