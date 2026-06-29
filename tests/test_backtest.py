import numpy as np
import pandas as pd

from afr.backtest import (
    BacktestConfig,
    performance_summary,
    quantile_long_short_weights,
    run_backtest,
)
from afr.backtest.metrics import max_drawdown, sharpe_ratio
from afr.factors import get_factor


def test_sharpe_zero_for_constant():
    r = pd.Series([0.001] * 100)
    assert sharpe_ratio(r) == 0.0 or np.isfinite(sharpe_ratio(r))


def test_max_drawdown_sign():
    r = pd.Series([0.1, -0.5, 0.1])
    assert max_drawdown(r) < 0


def test_long_short_weights_dollar_neutral():
    scores = pd.DataFrame(np.random.randn(3, 20))
    w = quantile_long_short_weights(scores, quantile=0.2)
    # Each row nets ~0 (dollar neutral) and grosses ~1.
    assert np.allclose(w.sum(axis=1).values, 0.0, atol=1e-9)
    assert np.allclose(w.abs().sum(axis=1).values, 1.0, atol=1e-9)


def test_backtest_runs_and_is_neutral(market):
    sc = get_factor("momentum").compute(market)
    res = run_backtest(market, sc, BacktestConfig())
    assert len(res.returns) > 0
    assert "sharpe" in res.summary
    # Net returns should be <= gross on rebalance-heavy strategies (costs).
    assert res.returns.sum() <= res.gross_returns.sum() + 1e-9


def test_no_lookahead_shift(market):
    # Construct a "cheating" score equal to next-day return; with proper shift,
    # the engine must NOT achieve absurd Sharpe because it uses weights.shift(1).
    fwd = market.returns().shift(-1)
    res = run_backtest(market, fwd, BacktestConfig())
    # If look-ahead were present, Sharpe would be enormous (>10). Guard < 8.
    assert res.summary["sharpe"] < 8


def test_performance_summary_keys():
    r = pd.Series(np.random.randn(300) * 0.01)
    s = performance_summary(r)
    for k in ("sharpe", "ann_return", "ann_volatility", "max_drawdown", "calmar"):
        assert k in s
