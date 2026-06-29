"""One-command, fully-offline end-to-end demo.

Runs the entire platform without any API keys:
  1. Generate reproducible synthetic market data (with embedded factor premia).
  2. Backtest each built-in factor.
  3. Learn a multi-factor blend with the PyTorch differentiable Sharpe optimizer.
  4. Run the agentic pipeline on a bundled momentum paper (heuristic LLM fallback).
  5. Build a full Markdown/HTML performance report.

Usage:  python examples/run_demo.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from afr.agents import run_research_pipeline  # noqa: E402
from afr.backtest import BacktestConfig, run_backtest  # noqa: E402
from afr.data import generate_synthetic_market  # noqa: E402
from afr.factors import get_factor, list_factors  # noqa: E402
from afr.factors.library import combine_factors  # noqa: E402
from afr.llm.embeddings import HashingEmbeddingProvider  # noqa: E402
from afr.optim import WeightLearnerConfig, learn_factor_weights  # noqa: E402
from afr.report import build_report  # noqa: E402
from afr.report.builder import factor_exposures_from_market  # noqa: E402


def _hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> int:
    _hr("1. Generating synthetic market data")
    md = generate_synthetic_market(start="2010-01-01", end="2023-12-31")
    print("Market:", md.describe())

    _hr("2. Backtesting built-in factors")
    panels = {}
    print(f"{'factor':16s} {'Sharpe':>7s} {'AnnRet':>8s} {'Vol':>7s} {'MaxDD':>8s} {'Turn/yr':>8s}")
    for name in list_factors():
        fac = get_factor(name)
        if not fac.available(md):
            continue
        scores = fac.compute(md)
        panels[name] = scores
        s = run_backtest(md, scores, BacktestConfig()).summary
        print(
            f"{name:16s} {s['sharpe']:7.2f} {100*s['ann_return']:7.1f}% "
            f"{100*s['ann_volatility']:6.1f}% {100*s['max_drawdown']:7.1f}% "
            f"{s.get('annual_turnover', 0):7.1f}x"
        )

    _hr("3. Learning a multi-factor blend (PyTorch differentiable Sharpe)")
    weights, learner = learn_factor_weights(md, panels, WeightLearnerConfig(epochs=300))
    print("Learned weights:", {k: round(v, 3) for k, v in weights.items()})
    eq = run_backtest(md, combine_factors(panels), BacktestConfig()).summary
    le = run_backtest(md, learner.composite_scores(panels), BacktestConfig()).summary
    print(f"Equal-weight blend Sharpe: {eq['sharpe']:.2f}")
    print(f"Learned blend Sharpe:      {le['sharpe']:.2f}  (delta {le['sharpe']-eq['sharpe']:+.2f})")

    _hr("4. Agentic pipeline: paper -> factor -> backtest -> report")
    paper = ROOT / "examples" / "sample_papers" / "momentum.txt"
    state = run_research_pipeline(
        market=md,
        paper_path=str(paper),
        llm=None,  # offline; uses heuristic extractor + template coder
        embedder=HashingEmbeddingProvider(),
    )
    print("\nAgent log:")
    for line in state.log:
        print("  -", line)

    _hr("5. Building the performance report")
    exposures = factor_exposures_from_market(state.backtest, md)
    out_dir = ROOT / "data" / "outputs" / "demo_report"
    art = build_report(
        definition=state.definition,
        result=state.backtest,
        commentary=state.commentary,
        code=state.code,
        out_dir=out_dir,
        exposures=exposures,
    )
    print(f"\nReport (Markdown): {art.markdown_path}")
    print(f"Report (HTML):     {art.html_path}")
    print("\nDemo complete. Open the HTML report in a browser to view charts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
