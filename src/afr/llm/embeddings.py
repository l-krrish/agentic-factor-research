"""Embedding providers for RAG.

Tries cloud embeddings matching the chat provider (Azure/OpenAI), then falls
back to a local ``sentence-transformers`` model, and finally to a deterministic
hashing embedder so the RAG pipeline *always* works offline (e.g. in tests/CI).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from afr.config import LLMConfig, get_settings
from afr.logging_utils import get_logger

log = get_logger(__name__)


def _embed_with_retry(client, deployment, texts, *, retries: int = 3, backoff: float = 3.0):
    """Embeddings call with retry on transient Azure errors.

    Newly-created Azure deployments can intermittently return 404
    ``DeploymentNotFound`` while propagating, and 429 under rate limits. We retry
    a few times with backoff before letting the error surface (the caller then
    falls back to local embeddings).
    """
    last_exc = None
    for attempt in range(retries):
        try:
            return client.embeddings.create(model=deployment, input=texts)
        except Exception as e:  # noqa: BLE001 - inspect to decide on retry
            msg = str(e).lower()
            transient = "deploymentnotfound" in msg or "429" in msg or "rate limit" in msg or "503" in msg
            last_exc = e
            if not transient or attempt == retries - 1:
                raise
            wait = backoff * (attempt + 1)
            log.warning("Transient embeddings error (%s); retrying in %.0fs...", e, wait)
            time.sleep(wait)
    raise last_exc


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
        # 3-large returns 3072-dim, 3-small/ada return 1536. This is only a hint;
        # the true dimension is taken from the API response at index-build time.
        self.dim = 3072 if "large" in (self.deployment or "").lower() else 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = _embed_with_retry(self.client, self.deployment, texts)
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
