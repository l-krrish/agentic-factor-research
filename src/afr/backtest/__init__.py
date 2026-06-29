"""Vectorized long-short backtesting and performance analytics."""

from __future__ import annotations

from afr.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from afr.backtest.metrics import (
    drawdown_series,
    equity_curve,
    factor_exposures,
    performance_summary,
)
from afr.backtest.portfolio import quantile_long_short_weights

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "run_backtest",
    "quantile_long_short_weights",
    "performance_summary",
    "equity_curve",
    "drawdown_series",
    "factor_exposures",
]
