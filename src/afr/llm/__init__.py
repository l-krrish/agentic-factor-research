"""Pluggable LLM + embedding providers (Azure OpenAI / OpenAI / Ollama)."""

from __future__ import annotations

from afr.llm.embeddings import EmbeddingProvider, get_embedding_provider
from afr.llm.provider import (
    ChatMessage,
    LLMProvider,
    LLMUnavailableError,
    get_llm_provider,
)

__all__ = [
    "ChatMessage",
    "LLMProvider",
    "LLMUnavailableError",
    "get_llm_provider",
    "EmbeddingProvider",
    "get_embedding_provider",
]
