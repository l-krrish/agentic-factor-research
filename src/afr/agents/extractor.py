"""Extractor agent: paper text -> structured factor definition (via RAG + LLM)."""

from __future__ import annotations

from afr.agents.heuristics import heuristic_extract
from afr.agents.prompts import EXTRACTOR_SYSTEM, EXTRACTOR_USER
from afr.llm.provider import LLMProvider, LLMUnavailableError
from afr.logging_utils import get_logger
from afr.rag.retriever import PaperRetriever

log = get_logger(__name__)

_QUERIES = [
    "How is the factor defined and constructed?",
    "What is the signal formula and ranking procedure?",
    "What data and lookback window are required to compute the signal?",
]

_REQUIRED_KEYS = {
    "factor_name", "description", "formula", "direction",
    "data_required", "lookback_days", "skip_days", "rebalance", "closest_builtin",
}


def extract_factor_definition(
    retriever: PaperRetriever,
    llm: LLMProvider | None,
) -> dict:
    """Return a structured factor definition. Falls back to heuristics if no LLM."""
    context = "\n\n".join(retriever.context(q, k=4, max_chars=1800) for q in _QUERIES)

    if llm is None:
        log.info("Extractor: no LLM provided, using heuristic extraction.")
        return heuristic_extract(retriever.full_text)

    try:
        definition = llm.complete_json(
            EXTRACTOR_USER.format(context=context[:6000]),
            system=EXTRACTOR_SYSTEM,
            temperature=0.0,
        )
    except (LLMUnavailableError, Exception) as e:
        log.warning("Extractor LLM failed (%s); falling back to heuristics.", e)
        return heuristic_extract(retriever.full_text)

    missing = _REQUIRED_KEYS - set(definition)
    if missing:
        log.warning("Extractor LLM output missing keys %s; backfilling from heuristics.", missing)
        fallback = heuristic_extract(retriever.full_text)
        for k in missing:
            definition[k] = fallback.get(k)
    definition["_source"] = "llm"
    return definition
