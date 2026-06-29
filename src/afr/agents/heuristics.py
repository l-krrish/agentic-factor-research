"""Offline fallbacks so the full pipeline runs with no LLM key.

The heuristic extractor keyword-matches the paper text to a built-in factor, and
the heuristic coder emits the corresponding built-in implementation as source.
This keeps the end-to-end demo (and CI) fully functional without credentials,
while the real LLM agents provide the "agentic" experience when configured.
"""

from __future__ import annotations

import re

_KEYWORDS = {
    "momentum": ["momentum", "12-1", "12 minus 1", "past return", "winner", "loser", "jegadeesh"],
    "value": ["value", "book-to-market", "book to market", "b/m", "hml", "cheap", "valuation"],
    "quality": ["quality", "profitability", "roe", "gross profit", "qmj", "earnings quality"],
    "low_volatility": ["low volatility", "low-volatility", "low vol", "betting against beta",
                       "minimum variance", "idiosyncratic volatility", "low beta"],
}

_BUILTIN_DEFINITIONS = {
    "momentum": {
        "factor_name": "momentum_12_1",
        "description": "Jegadeesh-Titman 12-1 momentum: cumulative return over the past "
        "12 months skipping the most recent month.",
        "formula": "P[t-21] / P[t-252] - 1 (higher = winner)",
        "direction": "long_high",
        "data_required": ["prices"],
        "lookback_days": 252,
        "skip_days": 21,
        "rebalance": "ME",
        "closest_builtin": "momentum",
        "citation": "Jegadeesh & Titman (1993)",
    },
    "value": {
        "factor_name": "value_btm",
        "description": "Value via book-to-market; cheaper stocks (higher B/M) score higher.",
        "formula": "book_to_market (higher = cheaper = long)",
        "direction": "long_high",
        "data_required": ["book_to_market"],
        "lookback_days": 0,
        "skip_days": 0,
        "rebalance": "ME",
        "closest_builtin": "value",
        "citation": "Fama & French (1992)",
    },
    "quality": {
        "factor_name": "quality_profitability",
        "description": "Quality via profitability (ROE / gross profitability); more "
        "profitable firms score higher.",
        "formula": "mean(roe, gross_profitability) (higher = long)",
        "direction": "long_high",
        "data_required": ["roe", "gross_profitability"],
        "lookback_days": 0,
        "skip_days": 0,
        "rebalance": "ME",
        "closest_builtin": "quality",
        "citation": "Asness, Frazzini & Pedersen (2019, QMJ)",
    },
    "low_volatility": {
        "factor_name": "low_volatility",
        "description": "Low-volatility anomaly: rank stocks by negative trailing "
        "realized volatility; lower vol scores higher.",
        "formula": "-rolling_std(returns, 126) (lower vol = long)",
        "direction": "long_low",
        "data_required": ["prices"],
        "lookback_days": 126,
        "skip_days": 0,
        "rebalance": "ME",
        "closest_builtin": "low_volatility",
        "citation": "Ang, Hodrick, Xing & Zhang (2006)",
    },
}


def heuristic_extract(text: str) -> dict:
    """Pick the best-matching built-in factor by keyword frequency."""
    lower = text.lower()
    scores = {
        fac: sum(len(re.findall(re.escape(kw), lower)) for kw in kws)
        for fac, kws in _KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = "momentum"  # sensible default
    definition = dict(_BUILTIN_DEFINITIONS[best])
    definition["_match_scores"] = scores
    definition["_source"] = "heuristic"
    return definition


_BUILTIN_SOURCE = {
    "momentum": '''
def compute_factor(md):
    p = md.prices
    # 12-1 momentum: skip most recent month to avoid short-term reversal
    return p.shift(21) / p.shift(252) - 1.0
''',
    "value": '''
def compute_factor(md):
    chars = md.characteristics
    if "book_to_market" not in chars:
        import numpy as np
        return md.prices * np.nan
    return chars["book_to_market"]
''',
    "quality": '''
def compute_factor(md):
    chars = md.characteristics
    cols = [c for c in ("roe", "gross_profitability") if c in chars]
    if not cols:
        import numpy as np
        return md.prices * np.nan
    out = None
    for c in cols:
        out = chars[c] if out is None else out + chars[c]
    return out / len(cols)
''',
    "low_volatility": '''
def compute_factor(md):
    rets = md.returns()
    vol = rets.rolling(126, min_periods=63).std()
    return -vol
''',
}


def heuristic_code(definition: dict) -> str:
    builtin = definition.get("closest_builtin", "momentum")
    if builtin not in _BUILTIN_SOURCE:
        builtin = "momentum"
    return _BUILTIN_SOURCE[builtin].strip() + "\n"
