"""Report-writer agent: turn a definition + metrics into a markdown commentary."""

from __future__ import annotations

import json

from afr.agents.prompts import REPORT_SYSTEM, REPORT_USER
from afr.llm.provider import LLMProvider, LLMUnavailableError
from afr.logging_utils import get_logger

log = get_logger(__name__)


def _fallback_commentary(definition: dict, metrics: dict) -> str:
    name = definition.get("factor_name", "the factor")
    sharpe = metrics.get("sharpe", 0.0)
    ann = 100 * metrics.get("ann_return", 0.0)
    mdd = 100 * metrics.get("max_drawdown", 0.0)
    turn = metrics.get("annual_turnover", 0.0)
    verdict = (
        "a strong risk-adjusted profile" if sharpe > 1
        else "a modest but positive profile" if sharpe > 0.3
        else "weak standalone performance"
    )
    return (
        f"### Research note: {name}\n\n"
        f"{definition.get('description', '')}\n\n"
        f"Backtested as a dollar-neutral long-short quantile portfolio, the signal shows "
        f"{verdict}: an annualized return of {ann:.1f}% with a Sharpe ratio of {sharpe:.2f} "
        f"and a maximum drawdown of {mdd:.1f}%. Annual turnover is approximately {turn:.1f}x, "
        f"so realized performance is sensitive to transaction costs.\n\n"
        f"**Risks & caveats.** Single-factor signals are regime-dependent and can experience "
        f"prolonged drawdowns; the reported metrics are in-sample on the chosen universe and do "
        f"not account for capacity, borrow costs, or slippage beyond the modeled bps.\n\n"
        f"**Suggested improvement.** Combine this signal with lowly-correlated factors and learn "
        f"the blend weights (see the PyTorch weight learner) to improve the Sharpe ratio and "
        f"reduce drawdowns via diversification.\n"
    )


def write_commentary(
    definition: dict,
    metrics: dict,
    llm: LLMProvider | None,
) -> str:
    if llm is None:
        return _fallback_commentary(definition, metrics)
    payload = {k: v for k, v in definition.items() if not k.startswith("_")}
    try:
        return llm.complete(
            REPORT_USER.format(
                definition=json.dumps(payload, indent=2),
                metrics=json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2),
            ),
            system=REPORT_SYSTEM,
            temperature=0.3,
            max_tokens=700,
        )
    except (LLMUnavailableError, Exception) as e:
        log.warning("Report LLM failed (%s); using template commentary.", e)
        return _fallback_commentary(definition, metrics)
