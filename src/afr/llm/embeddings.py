"""Embedding providers for RAG.

Tries cloud embeddings matching the chat provider (Azure/OpenAI), then falls
back to a local ``sentence-transformers`` model, and finally to a deterministic
hashing embedder so the RAG pipeline *always* works offline (e.g. in tests/CI).
"""

from __future__ import annotations

import hashlib

import numpy as np

from afr.config import LLMConfig, get_settings
from afr.logging_utils import get_logger

log = get_logger(__name__)


class EmbeddingProvider:
    name = "base"
    dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class AzureEmbeddingProvider(EmbeddingProvider):
    name = "azure"

    def __init__(self, cfg: LLMConfig):
        from openai import AzureOpenAI

        if not (cfg.azure_endpoint and cfg.azure_api_key):
            raise RuntimeError("Azure embeddings not configured.")
        self.client = AzureOpenAI(
            azure_endpoint=cfg.azure_endpoint,
            api_key=cfg.azure_api_key,
            api_version=cfg.azure_api_version,
        )
        self.deployment = cfg.azure_embed_deployment
        self.dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.deployment, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    name = "openai"

    def __init__(self, cfg: LLMConfig):
        from openai import OpenAI

        if not cfg.openai_api_key:
            raise RuntimeError("OpenAI embeddings not configured.")
        self.client = OpenAI(api_key=cfg.openai_api_key)
        self.model = cfg.openai_embed_model
        self.dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)


class LocalEmbeddingProvider(EmbeddingProvider):
    name = "sentence-transformers"

    def __init__(self, cfg: LLMConfig):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(cfg.local_embed_model)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True), dtype=np.float32
        )


class HashingEmbeddingProvider(EmbeddingProvider):
    """Deterministic, dependency-free fallback (bag-of-hashed-tokens).

    Not semantically rich, but keeps the entire RAG path functional with zero
    network and zero heavy deps, which is ideal for tests and offline demos.
    """

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


def get_embedding_provider(prefer: str | None = None) -> EmbeddingProvider:
    cfg = get_settings().llm
    order = [prefer] if prefer else [cfg.provider, "sentence-transformers", "hashing"]
    for name in order:
        try:
            if name in ("azure",):
                return AzureEmbeddingProvider(cfg)
            if name in ("openai",):
                return OpenAIEmbeddingProvider(cfg)
            if name in ("sentence-transformers", "local"):
                return LocalEmbeddingProvider(cfg)
            if name in ("hashing", "ollama"):
                # Ollama has no first-class embeddings here; use local hashing.
                return HashingEmbeddingProvider()
        except Exception as e:  # pragma: no cover - fall through
            log.warning("Embedding provider '%s' unavailable (%s); trying next.", name, e)
    log.warning("Falling back to hashing embeddings.")
    return HashingEmbeddingProvider()
