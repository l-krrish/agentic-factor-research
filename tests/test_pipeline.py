from pathlib import Path

from afr.agents import run_research_pipeline
from afr.backtest import BacktestConfig
from afr.llm.embeddings import HashingEmbeddingProvider
from afr.report import build_report
from afr.report.builder import factor_exposures_from_market

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_papers" / "momentum.txt"


def test_end_to_end_offline(market, tmp_path):
    state = run_research_pipeline(
        market=market,
        paper_path=str(SAMPLE),
        llm=None,
        embedder=HashingEmbeddingProvider(),
        config=BacktestConfig(),
    )
    assert state.definition is not None
    assert state.code is not None and "compute_factor" in state.code
    assert state.backtest is not None
    assert state.commentary
    # Momentum paper -> momentum factor.
    assert state.definition["closest_builtin"] == "momentum"

    exposures = factor_exposures_from_market(state.backtest, market)
    art = build_report(
        definition=state.definition,
        result=state.backtest,
        commentary=state.commentary,
        code=state.code,
        out_dir=tmp_path / "report",
        exposures=exposures,
    )
    assert art.markdown_path.exists()
    assert art.html_path.exists()
    assert (tmp_path / "report" / "metrics.json").exists()
    assert all(Path(p).exists() for p in art.chart_paths.values())


def test_pipeline_recovers_from_bad_code(market, monkeypatch):
    # Force the coder to emit invalid code twice, then ensure the pipeline still
    # finishes via the template fallback.
    import afr.agents.pipeline as pipe

    calls = {"n": 0}

    def bad_code(definition, llm, retry_hint=""):
        calls["n"] += 1
        return "def compute_factor(md):\n    return 1\n"  # invalid (not a DataFrame)

    monkeypatch.setattr(pipe, "generate_factor_code", bad_code)
    state = run_research_pipeline(
        market=market,
        paper_path=str(SAMPLE),
        llm=None,
        embedder=HashingEmbeddingProvider(),
        max_code_retries=2,
    )
    # Tried code several times, then fell back to a working template + backtest.
    assert calls["n"] >= 3
    assert state.backtest is not None
