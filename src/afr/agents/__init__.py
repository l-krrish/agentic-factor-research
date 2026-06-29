"""Agentic pipeline: paper -> factor definition -> code -> validation -> backtest -> report."""

from __future__ import annotations

from afr.agents.pipeline import ResearchPipeline, ResearchState, run_research_pipeline

__all__ = ["ResearchPipeline", "ResearchState", "run_research_pipeline"]
