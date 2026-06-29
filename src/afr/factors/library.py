"""Built-in factor library.

Each factor is point-in-time safe: the score on date ``t`` uses only information
observable at the close of ``t``. The backtester then realizes returns over
``t -> t+1``.
"""

from __future__ import annotations

import pandas as pd

from afr.data.schema import MarketData
from afr.factors.base import Factor


class MomentumFactor(Factor):
    """Jegadeesh-Titman style 12-1 momentum.

    Cumulative return from ``t - lookback`` to ``t - skip`` (skipping the most
    recent month to avoid short-term reversal). Higher = winner.
    """

    name = "momentum"

    def __init__(self, lookback: int = 252, skip: int = 21, **kwargs):
        super().__init__(**kwargs)
        self.lookback = lookback
        self.skip = skip

    def _raw(self, md: MarketData) -> pd.DataFrame:
        p = md.prices
        return p.shift(self.skip) / p.shift(self.lookback) - 1.0


class ValueFactor(Factor):
    """Value via book-to-market (higher = cheaper = higher expected return)."""

    name = "value"
    requires_characteristics = ("book_to_market",)

    def __init__(self, characteristic: str = "book_to_market", **kwargs):
        super().__init__(**kwargs)
        self.characteristic = characteristic
        self.requires_characteristics = (characteristic,)

    def _raw(self, md: MarketData) -> pd.DataFrame:
        if self.characteristic not in md.characteristics:
            return pd.DataFrame(index=md.prices.index, columns=md.prices.columns, dtype=float)
        return md.characteristics[self.characteristic]


class QualityFactor(Factor):
    """Quality via profitability (ROE / gross profitability). Higher = better."""

    name = "quality"
    requires_characteristics = ("roe",)

    def __init__(self, characteristics: tuple[str, ...] = ("roe", "gross_profitability"), **kwargs):
        super().__init__(**kwargs)
        self._chars = characteristics
        self.requires_characteristics = (characteristics[0],)

    def _raw(self, md: MarketData) -> pd.DataFrame:
        present = [c for c in self._chars if c in md.characteristics]
        if not present:
            return pd.DataFrame(index=md.prices.index, columns=md.prices.columns, dtype=float)
        # Average of available profitability proxies.
        stacked = sum(md.characteristics[c] for c in present) / len(present)
        return stacked


class LowVolatilityFactor(Factor):
    """Low-volatility anomaly: rank by *negative* trailing volatility.

    Higher score = lower realized vol = (empirically) higher risk-adjusted return.
    """

    name = "low_volatility"

    def __init__(self, window: int = 126, **kwargs):
        super().__init__(**kwargs)
        self.window = window

    def _raw(self, md: MarketData) -> pd.DataFrame:
        rets = md.returns()
        vol = rets.rolling(self.window, min_periods=self.window // 2).std()
        return -vol


FACTOR_REGISTRY: dict[str, type[Factor]] = {
    "momentum": MomentumFactor,
    "value": ValueFactor,
    "quality": QualityFactor,
    "low_volatility": LowVolatilityFactor,
}


def list_factors() -> list[str]:
    return sorted(FACTOR_REGISTRY)


def get_factor(name: str, **kwargs) -> Factor:
    key = name.lower()
    if key not in FACTOR_REGISTRY:
        raise KeyError(f"Unknown factor '{name}'. Available: {list_factors()}")
    return FACTOR_REGISTRY[key](**kwargs)


def combine_factors(
    factors: dict[str, pd.DataFrame], weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """Linearly combine standardized factor panels into a composite score."""
    if not factors:
        raise ValueError("No factors to combine.")
    names = list(factors)
    w = weights or {n: 1.0 / len(names) for n in names}
    total = sum(abs(v) for v in w.values()) or 1.0
    composite = None
    for n in names:
        contrib = factors[n].fillna(0.0) * (w.get(n, 0.0) / total)
        composite = contrib if composite is None else composite + contrib
    return composite
