"""Factor base class and cross-sectional helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import pandas as pd

from afr.data.schema import MarketData


def winsorize(df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """Clip each row (cross-section) to its [lower, upper] quantiles."""
    lo = df.quantile(lower, axis=1)
    hi = df.quantile(upper, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def cross_sectional_zscore(df: pd.DataFrame, winsor: bool = True) -> pd.DataFrame:
    """Standardize each date's cross-section to mean 0, std 1."""
    if winsor:
        df = winsorize(df)
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, pd.NA)
    return df.sub(mu, axis=0).div(sd, axis=0)


class Factor(ABC):
    """Base class for all factors.

    Subclasses implement :meth:`_raw` returning a date x ticker panel of raw
    signal values. :meth:`compute` standardizes them cross-sectionally so factors
    are comparable and combinable. A higher score = higher expected return.
    """

    name: str = "factor"
    requires_characteristics: tuple[str, ...] = ()

    def __init__(self, *, standardize: bool = True, winsor: bool = True):
        self.standardize = standardize
        self.winsor = winsor

    @abstractmethod
    def _raw(self, md: MarketData) -> pd.DataFrame:  # pragma: no cover - abstract
        ...

    def available(self, md: MarketData) -> bool:
        return all(c in md.characteristics for c in self.requires_characteristics)

    def compute(self, md: MarketData) -> pd.DataFrame:
        raw = self._raw(md)
        raw = raw.reindex(index=md.prices.index, columns=md.prices.columns)
        if self.standardize:
            return cross_sectional_zscore(raw, winsor=self.winsor)
        return raw

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.__class__.__name__}(name={self.name!r})"


class FunctionFactor(Factor):
    """Wraps a plain ``fn(md) -> DataFrame`` as a Factor.

    This is the bridge the *coder agent* uses: LLM-generated factor functions are
    wrapped here, gaining standardization and the same interface as built-ins.
    """

    def __init__(
        self,
        fn: Callable[[MarketData], pd.DataFrame],
        name: str = "generated",
        requires_characteristics: tuple[str, ...] = (),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._fn = fn
        self.name = name
        self.requires_characteristics = requires_characteristics

    def _raw(self, md: MarketData) -> pd.DataFrame:
        return self._fn(md)
