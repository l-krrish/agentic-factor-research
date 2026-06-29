"""Coder agent: factor definition -> `compute_factor(md)` source code."""

from __future__ import annotations

import json

from afr.agents.heuristics import heuristic_code
from afr.agents.prompts import CODER_SYSTEM, CODER_USER
from afr.llm.provider import LLMProvider, LLMUnavailableError
from afr.logging_utils import get_logger

log = get_logger(__name__)


def _strip_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        lines = code.splitlines()
        lines = lines[1:] if lines[0].startswith("```") else lines
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        code = "\n".join(lines)
    return code.strip() + "\n"


def generate_factor_code(
    definition: dict,
    llm: LLMProvider | None,
    *,
    retry_hint: str = "",
) -> str:
    """Produce factor source. Falls back to a built-in template without an LLM."""
    if llm is None:
        log.info("Coder: no LLM provided, using built-in template code.")
        return heuristic_code(definition)

    payload = {k: v for k, v in definition.items() if not k.startswith("_")}
    try:
        code = llm.complete(
            CODER_USER.format(
                definition=json.dumps(payload, indent=2),
                retry_hint=f"Previous attempt failed: {retry_hint}\n" if retry_hint else "",
            ),
            system=CODER_SYSTEM,
            temperature=0.0,
            max_tokens=1200,
        )
    except (LLMUnavailableError, Exception) as e:
        log.warning("Coder LLM failed (%s); falling back to template.", e)
        return heuristic_code(definition)

    code = _strip_fences(code)
    if "def compute_factor" not in code:
        log.warning("Coder LLM output lacked compute_factor; using template.")
        return heuristic_code(definition)
    return code
