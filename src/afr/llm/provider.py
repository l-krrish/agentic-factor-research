"""Chat LLM provider abstraction.

One interface, three backends selected by ``AFR_LLM_PROVIDER``:

* ``azure``  -> Azure OpenAI (default; uses your deployment names)
* ``openai`` -> public OpenAI API
* ``ollama`` -> local models (Llama 3 / Mistral) over HTTP

The rest of the codebase only depends on :class:`LLMProvider`, so swapping
backends is a config change, never a code change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from afr.config import LLMConfig, get_settings
from afr.logging_utils import get_logger

log = get_logger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when no LLM backend is configured/reachable."""


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class LLMProvider:
    """Base chat interface."""

    name = "base"

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        raise NotImplementedError

    def complete(self, prompt: str, *, system: str | None = None, **kwargs) -> str:
        msgs = []
        if system:
            msgs.append(ChatMessage("system", system))
        msgs.append(ChatMessage("user", prompt))
        return self.chat(msgs, **kwargs)

    def complete_json(self, prompt: str, *, system: str | None = None, **kwargs) -> dict[str, Any]:
        kwargs["json_mode"] = True
        raw = self.complete(prompt, system=system, **kwargs)
        return _safe_json(raw)


def _safe_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{") :] if "{" in raw else raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def _create_with_compat(client, kwargs: dict[str, Any]):
    """Call chat.completions.create, adapting to model-specific API differences.

    Newer Azure/OpenAI models (GPT-5 / o-series reasoning models) changed the
    contract: they require ``max_completion_tokens`` instead of ``max_tokens`` and
    reject a non-default ``temperature``. Older models (gpt-4o) use the original
    parameters. We optimistically send the classic params and, if the API rejects
    one, drop/rename it and retry, so the same code works across model families.
    """
    kwargs = dict(kwargs)
    for _ in range(4):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - inspect message to adapt params
            msg = str(e).lower()
            changed = False
            if "max_tokens" in msg and "max_completion_tokens" in msg and "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                changed = True
            elif "unsupported parameter" in msg and "max_tokens" in msg and "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                changed = True
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature")
                changed = True
            if "response_format" in msg and "response_format" in kwargs:
                kwargs.pop("response_format")
                changed = True
            if not changed:
                raise
    return client.chat.completions.create(**kwargs)


# --------------------------------------------------------------------------- #
# Azure OpenAI
# --------------------------------------------------------------------------- #
class AzureOpenAIProvider(LLMProvider):
    name = "azure"

    def __init__(self, cfg: LLMConfig):
        if not (cfg.azure_endpoint and cfg.azure_api_key):
            raise LLMUnavailableError(
                "Azure OpenAI not configured. Set AZURE_OPENAI_ENDPOINT and "
                "AZURE_OPENAI_API_KEY in your .env."
            )
        from openai import AzureOpenAI

        self.cfg = cfg
        self.client = AzureOpenAI(
            azure_endpoint=cfg.azure_endpoint,
            api_key=cfg.azure_api_key,
            api_version=cfg.azure_api_version,
        )
        self.deployment = cfg.azure_chat_deployment

    def chat(self, messages, *, temperature=0.1, max_tokens=2048, json_mode=False) -> str:
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": [m.as_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = _create_with_compat(self.client, kwargs)
        return resp.choices[0].message.content or ""


# --------------------------------------------------------------------------- #
# Public OpenAI
# --------------------------------------------------------------------------- #
class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, cfg: LLMConfig):
        if not cfg.openai_api_key:
            raise LLMUnavailableError("OpenAI not configured. Set OPENAI_API_KEY in your .env.")
        from openai import OpenAI

        self.cfg = cfg
        self.client = OpenAI(api_key=cfg.openai_api_key)
        self.model = cfg.openai_chat_model

    def chat(self, messages, *, temperature=0.1, max_tokens=2048, json_mode=False) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [m.as_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = _create_with_compat(self.client, kwargs)
        return resp.choices[0].message.content or ""


# --------------------------------------------------------------------------- #
# Ollama (local)
# --------------------------------------------------------------------------- #
class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.base_url = cfg.ollama_base_url.rstrip("/")
        self.model = cfg.ollama_chat_model

    def chat(self, messages, *, temperature=0.1, max_tokens=2048, json_mode=False) -> str:
        import requests

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.as_dict() for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
            r.raise_for_status()
        except Exception as e:  # pragma: no cover - network
            raise LLMUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from e
        return r.json().get("message", {}).get("content", "")


_PROVIDERS = {
    "azure": AzureOpenAIProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}


def get_llm_provider(provider: str | None = None) -> LLMProvider:
    cfg = get_settings().llm
    name = (provider or cfg.provider or "azure").lower()
    if name not in _PROVIDERS:
        raise LLMUnavailableError(
            f"Unknown LLM provider '{name}'. Choose one of {sorted(_PROVIDERS)}."
        )
    log.info("Using LLM provider: %s", name)
    return _PROVIDERS[name](cfg)
