"""Assemble a full Markdown (and optional HTML/PDF) report from a pipeline run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from afr.backtest.engine import BacktestResult
from afr.logging_utils import get_logger
from afr.report.charts import save_report_charts

log = get_logger(__name__)

_TEMPLATE_DIR = Path(__file__).parent / "templates"


@dataclass
class ReportArtifacts:
    markdown_path: Path
    html_path: Path | None
    chart_paths: dict[str, str]
    markdown: str


def _render_markdown(context: dict) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html",)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.md.j2").render(**context)


def build_report(
    *,
    definition: dict,
    result: BacktestResult,
    commentary: str,
    code: str,
    out_dir: str | Path,
    exposures: dict | None = None,
    title: str | None = None,
    make_html: bool = True,
) -> ReportArtifacts:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_dir = out_dir / "charts"
    charts = save_report_charts(result, chart_dir)
    # Use paths relative to the markdown file so images resolve when viewed.
    rel_charts = {k: str(Path(v).relative_to(out_dir)) for k, v in charts.items()}

    eq = result.equity
    context = {
        "factor_name": definition.get("factor_name", title or "factor"),
        "citation": definition.get("citation"),
        "description": definition.get("description", ""),
        "formula": definition.get("formula", ""),
        "direction": definition.get("direction", ""),
        "data_required": definition.get("data_required", []),
        "lookback_days": definition.get("lookback_days", 0),
        "skip_days": definition.get("skip_days", 0),
        "rebalance": definition.get("rebalance", "ME"),
        "source": definition.get("_source", "unknown"),
        "metrics": result.summary,
        "exposures": exposures or {},
        "charts": rel_charts,
        "commentary": commentary,
        "code": code.strip(),
        "backtest_window": f"{eq.index.min().date()} to {eq.index.max().date()}",
        "n_assets": result.weights.shape[1],
        "cost_bps": result.config.cost_bps,
    }

    markdown = _render_markdown(context)
    md_path = out_dir / "report.md"
    md_path.write_text(markdown, encoding="utf-8")

    # Persist machine-readable metrics alongside.
    (out_dir / "metrics.json").write_text(
        json.dumps({k: v for k, v in result.summary.items()}, indent=2), encoding="utf-8"
    )

    html_path = None
    if make_html:
        html_path = out_dir / "report.html"
        html_path.write_text(_markdown_to_html(markdown, out_dir), encoding="utf-8")

    log.info("Report written to %s", md_path)
    return ReportArtifacts(
        markdown_path=md_path, html_path=html_path, chart_paths=charts, markdown=markdown
    )


def _markdown_to_html(markdown: str, base_dir: Path) -> str:
    """Lightweight markdown->HTML (no hard dependency on a markdown lib)."""
    try:
        from markdown_it import MarkdownIt

        body = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    except Exception:  # pragma: no cover - fallback
        body = "<pre>" + markdown.replace("<", "&lt;") + "</pre>"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Factor Research Report</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 880px;
       margin: 2rem auto; padding: 0 1rem; line-height: 1.55; color: #1a1a1a; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
th, td {{ border: 1px solid #ddd; padding: 6px 12px; text-align: left; }}
th {{ background: #f5f5f7; }}
img {{ max-width: 100%; border: 1px solid #eee; border-radius: 6px; margin: 0.5rem 0; }}
pre {{ background: #0d1117; color: #e6edf3; padding: 1rem; border-radius: 8px; overflow-x: auto; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
h1, h2 {{ border-bottom: 1px solid #eee; padding-bottom: 0.3rem; }}
</style></head><body>
{body}
</body></html>"""


def factor_exposures_from_market(result: BacktestResult, market) -> dict:
    """Convenience: regress portfolio returns on a simple market factor."""
    from afr.backtest.metrics import factor_exposures

    rets = market.returns()
    fac = pd.DataFrame({"MKT": rets.mean(axis=1)})
    return factor_exposures(result.returns, fac)
