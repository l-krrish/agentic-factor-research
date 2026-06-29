"""Central configuration, loaded from environment / .env.

Importing this module never raises even if no .env exists; cloud credentials are
only validated lazily when an LLM provider is actually constructed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:  # python-dotenv is a hard dependency, but stay import-safe regardless.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - defensive
    pass


def _get(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name, default)
    if val is not None:
        val = val.strip()
    return val or default


@dataclass(frozen=True)
class LLMConfig:
    provider: str = field(default_factory=lambda: (_get("AFR_LLM_PROVIDER", "azure") or "azure").lower())

    # Azure OpenAI
    azure_endpoint: str | None = field(default_factory=lambda: _get("AZURE_OPENAI_ENDPOINT"))
    azure_api_key: str | None = field(default_factory=lambda: _get("AZURE_OPENAI_API_KEY"))
    azure_api_version: str = field(
        default_factory=lambda: _get("AZURE_OPENAI_API_VERSION", "2024-06-01") or "2024-06-01"
    )
    azure_chat_deployment: str | None = field(
        default_factory=lambda: _get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
    )
    azure_embed_deployment: str | None = field(
        default_factory=lambda: _get("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small")
    )

    # Public OpenAI
    openai_api_key: str | None = field(default_factory=lambda: _get("OPENAI_API_KEY"))
    openai_chat_model: str = field(
        default_factory=lambda: _get("OPENAI_CHAT_MODEL", "gpt-4o-mini") or "gpt-4o-mini"
    )
    openai_embed_model: str = field(
        default_factory=lambda: _get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        or "text-embedding-3-small"
    )

    # Ollama (local)
    ollama_base_url: str = field(
        default_factory=lambda: _get("OLLAMA_BASE_URL", "http://localhost:11434")
        or "http://localhost:11434"
    )
    ollama_chat_model: str = field(
        default_factory=lambda: _get("OLLAMA_CHAT_MODEL", "llama3.1") or "llama3.1"
    )

    # Local embedding fallback (sentence-transformers)
    local_embed_model: str = field(
        default_factory=lambda: _get(
            "AFR_LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        or "sentence-transformers/all-MiniLM-L6-v2"
    )


@dataclass(frozen=True)
class Paths:
    data_dir: Path = field(default_factory=lambda: Path(_get("AFR_DATA_DIR", "./data") or "./data"))
    cache_dir: Path = field(
        default_factory=lambda: Path(_get("AFR_CACHE_DIR", "./data/cache") or "./data/cache")
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes"

    def ensure(self) -> Paths:
        for p in (
            self.data_dir,
            self.cache_dir,
            self.raw_dir,
            self.processed_dir,
            self.outputs_dir,
            self.index_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class Settings:
    llm: LLMConfig = field(default_factory=LLMConfig)
    paths: Paths = field(default_factory=Paths)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
