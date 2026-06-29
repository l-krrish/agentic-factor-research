"""A thin vector store over FAISS with a NumPy fallback.

If ``faiss`` is installed we use an inner-product index (cosine on normalized
vectors); otherwise we fall back to brute-force NumPy similarity so the RAG path
works anywhere.
"""

from __future__ import annotations

import numpy as np

from afr.logging_utils import get_logger

log = get_logger(__name__)


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self._texts: list[str] = []
        self._meta: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._index = None
        self._use_faiss = False
        try:
            import faiss  # noqa: F401

            self._faiss = faiss
            self._index = faiss.IndexFlatIP(dim)
            self._use_faiss = True
        except Exception:  # pragma: no cover - optional dep
            self._faiss = None
            log.info("faiss not available; using NumPy brute-force search.")

    def add(self, vectors: np.ndarray, texts: list[str], metadata: list[dict] | None = None) -> None:
        vectors = _normalize(np.asarray(vectors, dtype=np.float32))
        metadata = metadata or [{} for _ in texts]
        self._texts.extend(texts)
        self._meta.extend(metadata)
        if self._use_faiss:
            self._index.add(vectors)
        else:
            self._vectors = (
                vectors if self._vectors is None else np.vstack([self._vectors, vectors])
            )

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[dict]:
        if not self._texts:
            return []
        q = _normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        k = min(k, len(self._texts))
        if self._use_faiss:
            scores, idx = self._index.search(q, k)
            scores, idx = scores[0], idx[0]
        else:
            sims = (self._vectors @ q.T).ravel()
            idx = np.argsort(-sims)[:k]
            scores = sims[idx]
        return [
            {"text": self._texts[i], "score": float(s), "metadata": self._meta[i]}
            for i, s in zip(idx, scores, strict=False)
            if i >= 0
        ]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._texts)
