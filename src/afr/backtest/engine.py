"""Vectorized long-short backtest engine.

Design choices that keep it correct and fast:

* **No look-ahead.** Target weights are decided from scores known at the close of
  a rebalance day ``d`` and earn the return of day ``d+1`` onward
  (``weights.shift(1) * returns``).
* **Hold-to-next-rebalance.** Targets are forward-filled between rebalances; the
  whole thing is a couple of vectorized pandas ops, no Python loop over days.
* **Costs.** Turnover-based transaction costs (in bps) are charged on the
  rebalance day.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from afr.backtest.metrics import (
    drawdown_series,
    equity_curve,
    performance_summary,
)
from afr.backtest.portfolio import quantile_long_short_weights
from afr.data.schema import MarketData
from afr.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class BacktestConfig:
    rebalance: str = "ME"          # pandas offset alias (month-end)
    quantile: float = 0.2          # top/bottom fraction for long/short legs
    cost_bps: float = 10.0         # round-trip transaction cost in basis points
    long_only: bool = False
    dollar_neutral: bool = True
    leverage: float = 1.0
    periods_per_year: int = 252


@dataclass
class BacktestResult:
    returns: pd.Series              # net daily portfolio returns
    gross_returns: pd.Series
    weights: pd.DataFrame           # daily weights in effect
    turnover: pd.Series             # turnover at each rebalance date
    summary: dict[str, float]
    benchmark_returns: pd.Series | None = None
    config: BacktestConfig = field(default_factory=BacktestConfig)
    metadata: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return equity_curve(self.returns)

    @property
    def drawdown(self) -> pd.Series:
        return drawdown_series(self.returns)

    @property
    def benchmark_equity(self) -> pd.Series | None:
        if self.benchmark_returns is None:
            return None
        return equity_curve(self.benchmark_returns)


def _rebalance_days(index: pd.DatetimeIndex, rule: str) -> list[pd.Timestamp]:
    labels = pd.Series(index=index, data=index).resample(rule).last().dropna()
    return list(labels.values)


def run_backtest(
    md: MarketData,
    scores: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Backtest a panel of cross-sectional ``scores`` on ``md``."""
    config = config or BacktestConfig()
    md = md.align()
    returns = md.returns().reindex(columns=md.prices.columns)
    scores = scores.reindex(index=md.prices.index, columns=md.prices.columns)

    rb_days = _rebalance_days(md.prices.index, config.rebalance)
    rb_days = [pd.Timestamp(d) for d in rb_days if d in scores.index]

    target_rows = {}
    for d in rb_days:
        row = scores.loc[d]
        if row.notna().sum() < 5:
            continue
        w = quantile_long_short_weights(
            row.to_frame().T,
            quantile=config.quantile,
            dollar_neutral=config.dollar_neutral,
            long_only=config.long_only,
        ).iloc[0]
        target_rows[d] = w * config.leverage

    if not target_rows:
        raise ValueError(
            "No valid rebalance dates produced weights. The factor may need more "
            "history before the first rebalance, or the universe is too small."
        )

    target = pd.DataFrame(target_rows).T.reindex(columns=md.prices.columns).fillna(0.0)
    target = target.sort_index()

    # Turnover at each rebalance (0.5 * L1 change); first entry trades in from cash.
    turnover = 0.5 * target.diff().abs().sum(axis=1)
    turnover.iloc[0] = 0.5 * target.iloc[0].abs().sum()

    # Daily weights in effect (forward-filled targets).
    weights_daily = target.reindex(md.prices.index).ffill().fillna(0.0)

    gross = (weights_daily.shift(1) * returns).sum(axis=1)

    # Costs charged on rebalance days.
    cost_rate = config.cost_bps / 1e4
    costs = pd.Series(0.0, index=md.prices.index)
    costs.loc[turnover.index] = turnover.values * cost_rate
    net = gross - costs

    # Equal-weight long-only benchmark over the same investable window.
    first_rb = target.index.min()
    bench = returns.loc[first_rb:].mean(axis=1)
    bench = bench.reindex(md.prices.index).fillna(0.0)

    rf = float(md.risk_free.mean() * config.periods_per_year) if md.risk_free is not None else 0.0
    summary = performance_summary(
        net.loc[first_rb:], rf=rf, periods=config.periods_per_year, turnover=turnover
    )
    summary["gross_sharpe"] = performance_summary(
        gross.loc[first_rb:], rf=rf, periods=config.periods_per_year
    )["sharpe"]

    log.info(
        "Backtest done | Sharpe=%.2f AnnRet=%.1f%% MDD=%.1f%% Turnover/yr=%.1f",
        summary.get("sharpe", 0.0),
        100 * summary.get("ann_return", 0.0),
        100 * summary.get("max_drawdown", 0.0),
        summary.get("annual_turnover", 0.0),
    )

    return BacktestResult(
        returns=net.loc[first_rb:],
        gross_returns=gross.loc[first_rb:],
        weights=weights_daily.loc[first_rb:],
        turnover=turnover,
        summary=summary,
        benchmark_returns=bench.loc[first_rb:],
        config=config,
        metadata={"n_rebalances": len(target), "first_rebalance": str(first_rb.date())},
    )
