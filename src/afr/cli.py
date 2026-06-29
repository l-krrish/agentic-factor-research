"""Command-line interface: `afr <command>`.

Commands:
  afr demo                       Run the offline end-to-end demo.
  afr factors                    List built-in factors.
  afr backtest --factor momentum Run a single built-in factor backtest.
  afr research --paper X.pdf     Run the agentic paper->factor pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

warnings.filterwarnings("ignore")


def _load_market(args):
    from afr.data import load_market_data

    return load_market_data(
        args.source, start=args.start, end=args.end, universe=getattr(args, "universe", None)
    )


def cmd_factors(_args) -> int:
    from afr.factors import list_factors

    print("Built-in factors:")
    for f in list_factors():
        print(f"  - {f}")
    return 0


def cmd_backtest(args) -> int:
    from afr.backtest import BacktestConfig, run_backtest
    from afr.factors import get_factor

    md = _load_market(args)
    factor = get_factor(args.factor)
    if not factor.available(md):
        print(f"Factor '{args.factor}' needs characteristics not in this data source.")
        return 1
    scores = factor.compute(md)
    res = run_backtest(md, scores, BacktestConfig(cost_bps=args.cost_bps))
    print(json.dumps({k: round(v, 4) for k, v in res.summary.items()}, indent=2))
    return 0


def cmd_research(args) -> int:
    from afr.agents import run_research_pipeline
    from afr.backtest import BacktestConfig
    from afr.llm.embeddings import get_embedding_provider
    from afr.report import build_report
    from afr.report.builder import factor_exposures_from_market

    md = _load_market(args)

    llm = None
    if not args.offline:
        try:
            from afr.llm import get_llm_provider

            llm = get_llm_provider()
        except Exception as e:
            print(f"[warn] LLM unavailable ({e}); running offline with heuristics.")

    embedder = get_embedding_provider("hashing" if args.offline else None)
    state = run_research_pipeline(
        market=md,
        paper_path=args.paper,
        llm=llm,
        embedder=embedder,
        config=BacktestConfig(cost_bps=args.cost_bps),
    )
    exposures = factor_exposures_from_market(state.backtest, md)
    art = build_report(
        definition=state.definition,
        result=state.backtest,
        commentary=state.commentary,
        code=state.code,
        out_dir=args.out,
        exposures=exposures,
    )
    print(f"\nReport: {art.markdown_path}")
    print(f"HTML:   {art.html_path}")
    print(json.dumps({k: round(v, 4) for k, v in state.backtest.summary.items()}, indent=2))
    return 0


def cmd_demo(args) -> int:
    from examples.run_demo import main as demo_main

    return demo_main()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="afr", description="Agentic AI Factor Research Platform")
    sub = p.add_subparsers(dest="command", required=True)

    def _common(sp):
        sp.add_argument("--source", default="synthetic", choices=["synthetic", "yfinance"])
        sp.add_argument("--universe", default="sp100_subset")
        sp.add_argument("--start", default="2010-01-01")
        sp.add_argument("--end", default="2023-12-31")
        sp.add_argument("--cost-bps", type=float, default=10.0, dest="cost_bps")

    sp = sub.add_parser("factors", help="List built-in factors")
    sp.set_defaults(func=cmd_factors)

    sp = sub.add_parser("backtest", help="Backtest a built-in factor")
    sp.add_argument("--factor", required=True)
    _common(sp)
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("research", help="Run the agentic paper->factor pipeline")
    sp.add_argument("--paper", required=True, help="Path to paper PDF or .txt")
    sp.add_argument("--out", default="data/outputs/research")
    sp.add_argument("--offline", action="store_true", help="Force heuristic mode (no LLM)")
    _common(sp)
    sp.set_defaults(func=cmd_research)

    sp = sub.add_parser("demo", help="Run the offline end-to-end demo")
    sp.set_defaults(func=cmd_demo)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
