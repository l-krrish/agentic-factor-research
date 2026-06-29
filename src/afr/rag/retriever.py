"""Build a retriever over a paper: ingest -> chunk -> embed -> index -> query."""

from __future__ import annotations

from pathlib import Path

from afr.ingest import chunk_text, load_text
from afr.llm.embeddings import EmbeddingProvider, get_embedding_provider
from afr.logging_utils import get_logger
from afr.rag.vector_store import VectorStore

log = get_logger(__name__)


class PaperRetriever:
    def __init__(self, embedder: EmbeddingProvider | None = None):
        self.embedder = embedder or get_embedding_provider()
        self.store: VectorStore | None = None
        self.title: str | None = None
        self.full_text: str = ""

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
        chunk_size: int = 1200,
        overlap: int = 200,
    ) -> PaperRetriever:
        text = load_text(path)
        return cls.from_text(
            text, title=Path(path).stem, embedder=embedder, chunk_size=chunk_size, overlap=overlap
        )

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        title: str | None = None,
        embedder: EmbeddingProvider | None = None,
        chunk_size: int = 1200,
        overlap: int = 200,
    ) -> PaperRetriever:
        self = cls(embedder=embedder)
        self.title = title
        self.full_text = text
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError("Document produced no chunks (empty text?).")
        try:
            vectors = self.embedder.embed([c.text for c in chunks])
        except Exception as e:
            from afr.llm.embeddings import HashingEmbeddingProvider

            log.warning(
                "Embedding provider '%s' failed (%s); falling back to local hashing "
                "embeddings for retrieval.",
                getattr(self.embedder, "name", "?"),
                e,
            )
            self.embedder = HashingEmbeddingProvider()
            vectors = self.embedder.embed([c.text for c in chunks])
        self.store = VectorStore(dim=vectors.shape[1])
        self.store.add(
            vectors,
            [c.text for c in chunks],
            [{"chunk_index": c.index, "start": c.start_char} for c in chunks],
        )
        log.info("Indexed %d chunks (embed dim=%d) for '%s'", len(chunks), vectors.shape[1], title)
        return self

    def query(self, question: str, k: int = 5) -> list[dict]:
        if self.store is None:
            raise RuntimeError("Retriever not built.")
        qv = self.embedder.embed([question])[0]
        return self.store.search(qv, k=k)

    def context(self, question: str, k: int = 5, max_chars: int = 4000) -> str:
        hits = self.query(question, k=k)
        out, total = [], 0
        for h in hits:
            snippet = h["text"]
            if total + len(snippet) > max_chars:
                snippet = snippet[: max_chars - total]
            out.append(snippet)
            total += len(snippet)
            if total >= max_chars:
                break
        return "\n\n---\n\n".join(out)
