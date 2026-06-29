"""Factor definitions.

A *factor* maps :class:`~afr.data.schema.MarketData` to a panel of cross-sectional
scores (date x ticker), where a higher score means a higher expected return (the
long leg of a long-short portfolio).
"""

from __future__ import annotations

from afr.factors.base import Factor, FunctionFactor, cross_sectional_zscore, winsorize
from afr.factors.library import (
    FACTOR_REGISTRY,
    LowVolatilityFactor,
    MomentumFactor,
    QualityFactor,
    ValueFactor,
    get_factor,
    list_factors,
)

__all__ = [
    "Factor",
    "FunctionFactor",
    "cross_sectional_zscore",
    "winsorize",
    "FACTOR_REGISTRY",
    "MomentumFactor",
    "ValueFactor",
    "QualityFactor",
    "LowVolatilityFactor",
    "get_factor",
    "list_factors",
]
