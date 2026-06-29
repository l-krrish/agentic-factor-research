"""Matplotlib charts for the performance report (saved as PNGs)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

from afr.backtest.engine import BacktestResult  # noqa: E402


def equity_curve_figure(result: BacktestResult):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    eq = result.equity
    ax.plot(eq.index, eq.values, label="Factor (long-short, net)", linewidth=1.6)
    if result.benchmark_equity is not None:
        be = result.benchmark_equity
        ax.plot(be.index, be.values, label="Equal-weight benchmark", linewidth=1.2, alpha=0.7)
    ax.set_title("Cumulative Growth of $1")
    ax.set_ylabel("Equity")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def drawdown_figure(result: BacktestResult):
    fig, ax = plt.subplots(figsize=(9, 3.0))
    dd = result.drawdown
    ax.fill_between(dd.index, dd.values, 0, color="tab:red", alpha=0.4)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def rolling_sharpe_figure(result: BacktestResult, window: int = 126):
    fig, ax = plt.subplots(figsize=(9, 3.0))
    r = result.returns
    import numpy as np

    rs = r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(252)
    ax.plot(rs.index, rs.values, color="tab:green", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Rolling Sharpe ({window}d)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def save_report_charts(result: BacktestResult, out_dir: str | Path) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, fn in (
        ("equity", equity_curve_figure),
        ("drawdown", drawdown_figure),
        ("rolling_sharpe", rolling_sharpe_figure),
    ):
        fig = fn(result)
        p = out_dir / f"{name}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths[name] = str(p)
    return paths
