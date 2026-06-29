"""Report generation: charts + Markdown/HTML from a backtest result."""

from __future__ import annotations

from afr.report.builder import ReportArtifacts, build_report
from afr.report.charts import equity_curve_figure, save_report_charts

__all__ = ["ReportArtifacts", "build_report", "equity_curve_figure", "save_report_charts"]
