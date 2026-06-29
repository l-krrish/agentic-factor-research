"""Agentic AI Factor Research Platform.

A flagship project that turns finance research papers into executable, backtested
factor strategies:

    paper (PDF) -> RAG extraction -> code generation -> validation
                -> vectorized backtest -> performance report

The quant core (`afr.data`, `afr.factors`, `afr.backtest`, `afr.optim`) runs fully
offline with no API keys. The agentic layer (`afr.agents`, `afr.rag`, `afr.llm`)
adds the paper->factor automation and is optional.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
