"""The end-to-end research pipeline, orchestrated as an agent graph.

Graph (LangGraph ``StateGraph`` when available, else an equivalent sequential
runner with the same retry semantics):

    ingest -> extract -> code -> validate --(fail & retries left)--> code
                                       \\--(pass)--> backtest -> report -> END

Each node mutates a shared :class:`ResearchState`. The validate->code edge is the
self-correcting loop: if generated code fails validation, the error is fed back to
the coder agent as a hint for the next attempt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from afr.agents.coder import generate_factor_code
from afr.agents.extractor import extract_factor_definition
from afr.agents.report_writer import write_commentary
from afr.agents.validator import ValidationResult, validate_factor_code
from afr.backtest import BacktestConfig, BacktestResult, run_backtest
from afr.data.schema import MarketData
from afr.factors.base import FunctionFactor
from afr.llm.provider import LLMProvider
from afr.logging_utils import get_logger
from afr.rag.retriever import PaperRetriever

log = get_logger(__name__)


@dataclass
class ResearchState:
    # inputs
    paper_path: str | None = None
    paper_text: str | None = None
    market: MarketData | None = None
    backtest_config: BacktestConfig = field(default_factory=BacktestConfig)
    max_code_retries: int = 2

    # working state
    retriever: PaperRetriever | None = None
    definition: dict | None = None
    code: str | None = None
    validation: ValidationResult | None = None
    attempt: int = 0
    retry_hint: str = ""

    # outputs
    scores: pd.DataFrame | None = None
    backtest: BacktestResult | None = None
    commentary: str | None = None
    log: list[str] = field(default_factory=list)

    def note(self, msg: str) -> None:
        self.log.append(msg)
        log.info(msg)


class ResearchPipeline:
    """Runs the agent graph. Holds the (optional) LLM and embedder."""

    def __init__(
        self,
        llm: LLMProvider | None = None,
        *,
        embedder: Any | None = None,
    ):
        self.llm = llm
        self.embedder = embedder

    # ----------------------------------------------------------------- nodes
    def ingest(self, state: ResearchState) -> ResearchState:
        if state.retriever is None:
            if state.paper_text is not None:
                state.retriever = PaperRetriever.from_text(
                    state.paper_text, title="paper", embedder=self.embedder
                )
            elif state.paper_path is not None:
                state.retriever = PaperRetriever.from_path(
                    state.paper_path, embedder=self.embedder
                )
            else:
                raise ValueError("Provide either paper_path or paper_text.")
        state.note(f"Ingested paper into {len(state.retriever.store)} chunks.")
        return state

    def extract(self, state: ResearchState) -> ResearchState:
        state.definition = extract_factor_definition(state.retriever, self.llm)
        state.note(
            f"Extracted factor '{state.definition.get('factor_name')}' "
            f"(source={state.definition.get('_source')})."
        )
        return state

    def code(self, state: ResearchState) -> ResearchState:
        state.attempt += 1
        state.code = generate_factor_code(state.definition, self.llm, retry_hint=state.retry_hint)
        state.note(f"Generated factor code (attempt {state.attempt}).")
        return state

    def validate(self, state: ResearchState) -> ResearchState:
        assert state.market is not None, "market data required"
        state.validation = validate_factor_code(state.code, state.market)
        if state.validation.ok:
            state.note(f"Validation OK (coverage={state.validation.coverage:.0%}).")
        else:
            state.retry_hint = state.validation.message
            state.note(f"Validation FAILED: {state.validation.message}")
        return state

    def backtest(self, state: ResearchState) -> ResearchState:
        factor = FunctionFactor(
            state.validation.compiled.fn,
            name=state.definition.get("factor_name", "generated"),
        )
        state.scores = factor.compute(state.market)
        state.backtest = run_backtest(state.market, state.scores, state.backtest_config)
        state.note(f"Backtest Sharpe={state.backtest.summary.get('sharpe'):.2f}.")
        return state

    def report(self, state: ResearchState) -> ResearchState:
        state.commentary = write_commentary(
            state.definition, state.backtest.summary, self.llm
        )
        state.note("Wrote research commentary.")
        return state

    def fallback(self, state: ResearchState) -> ResearchState:
        """Out of retries: use a guaranteed-valid built-in template factor.

        This is a separate node (not done inside the conditional edge) because
        LangGraph does not persist state mutations made inside routing functions.
        """
        from afr.agents.heuristics import heuristic_code

        state.note("Out of retries; using built-in template factor as fallback.")
        state.code = heuristic_code(state.definition)
        state.validation = validate_factor_code(state.code, state.market)
        return state

    # ----------------------------------------------------------- conditional
    def _after_validate(self, state: ResearchState) -> str:
        if state.validation and state.validation.ok:
            return "backtest"
        if state.attempt <= state.max_code_retries:
            return "code"
        return "fallback"

    # ---------------------------------------------------------------- runners
    def build_graph(self):
        """Compile a LangGraph StateGraph (if langgraph is installed)."""
        from langgraph.graph import END, StateGraph

        g = StateGraph(ResearchState)
        g.add_node("ingest", self.ingest)
        g.add_node("extract", self.extract)
        g.add_node("code", self.code)
        g.add_node("validate", self.validate)
        g.add_node("fallback", self.fallback)
        g.add_node("backtest", self.backtest)
        g.add_node("report", self.report)

        g.set_entry_point("ingest")
        g.add_edge("ingest", "extract")
        g.add_edge("extract", "code")
        g.add_edge("code", "validate")
        g.add_conditional_edges(
            "validate",
            self._after_validate,
            {"code": "code", "fallback": "fallback", "backtest": "backtest"},
        )
        g.add_edge("fallback", "backtest")
        g.add_edge("backtest", "report")
        g.add_edge("report", END)
        return g.compile()

    def run(self, state: ResearchState) -> ResearchState:
        """Run via LangGraph if available, else a sequential equivalent."""
        try:
            graph = self.build_graph()
            result = graph.invoke(state)
            # LangGraph may return a dict-like; normalize back to ResearchState.
            if isinstance(result, ResearchState):
                return result
            return _coerce_state(result, state)
        except ImportError:
            log.info("langgraph not installed; running sequential pipeline.")
            return self._run_sequential(state)

    def _run_sequential(self, state: ResearchState) -> ResearchState:
        self.ingest(state)
        self.extract(state)
        while True:
            self.code(state)
            self.validate(state)
            nxt = self._after_validate(state)
            if nxt == "backtest":
                break
            if nxt == "fallback":
                self.fallback(state)
                break
        self.backtest(state)
        self.report(state)
        return state


def _coerce_state(result: Any, original: ResearchState) -> ResearchState:
    if isinstance(result, ResearchState):
        return result
    if isinstance(result, dict):
        for k, v in result.items():
            if hasattr(original, k):
                setattr(original, k, v)
    return original


def run_research_pipeline(
    *,
    market: MarketData,
    paper_path: str | Path | None = None,
    paper_text: str | None = None,
    llm: LLMProvider | None = None,
    embedder: Any | None = None,
    config: BacktestConfig | None = None,
    max_code_retries: int = 2,
) -> ResearchState:
    """One-call entry point for the agentic paper->factor->backtest->report flow."""
    state = ResearchState(
        paper_path=str(paper_path) if paper_path else None,
        paper_text=paper_text,
        market=market,
        backtest_config=config or BacktestConfig(),
        max_code_retries=max_code_retries,
    )
    return ResearchPipeline(llm=llm, embedder=embedder).run(state)
