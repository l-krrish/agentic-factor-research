"""Streamlit UI for the Agentic AI Factor Research Platform.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Ensure `src` is importable when run via `streamlit run`.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from afr.agents import run_research_pipeline  # noqa: E402
from afr.backtest import BacktestConfig  # noqa: E402
from afr.data import load_market_data  # noqa: E402
from afr.factors import get_factor, list_factors  # noqa: E402
from afr.factors.library import combine_factors  # noqa: E402

st.set_page_config(page_title="Agentic Factor Research", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def _market(source: str, start: str, end: str, universe: str):
    return load_market_data(source, start=start, end=end, universe=universe)


def _metrics_row(summary: dict):
    c = st.columns(5)
    c[0].metric("Sharpe", f"{summary.get('sharpe', 0):.2f}")
    c[1].metric("Ann. Return", f"{summary.get('ann_return', 0) * 100:.1f}%")
    c[2].metric("Ann. Vol", f"{summary.get('ann_volatility', 0) * 100:.1f}%")
    c[3].metric("Max DD", f"{summary.get('max_drawdown', 0) * 100:.1f}%")
    c[4].metric("Turnover/yr", f"{summary.get('annual_turnover', 0):.1f}x")


def _plot_equity(result):
    eq = result.equity.rename("Factor")
    df = eq.to_frame()
    if result.benchmark_equity is not None:
        df["Benchmark"] = result.benchmark_equity
    st.line_chart(df)


# --------------------------------------------------------------------------- #
st.title("Agentic AI Factor Research Platform")
st.caption(
    "Upload a finance paper -> an LLM agent extracts the factor, generates code, "
    "validates it, backtests it, and writes a report."
)

with st.sidebar:
    st.header("Data")
    source = st.selectbox("Source", ["synthetic", "yfinance"], index=0)
    universe = st.selectbox("Universe (yfinance)", ["sp100_subset", "dow30"], index=0)
    start = st.text_input("Start", "2010-01-01")
    end = st.text_input("End", "2023-12-31")
    cost_bps = st.slider("Transaction cost (bps)", 0, 50, 10)
    st.header("Agent")
    offline = st.checkbox("Offline mode (no LLM, heuristics)", value=True)
    st.caption("Uncheck to use the configured LLM (Azure/OpenAI/Ollama via .env).")

tab_research, tab_explore, tab_blend = st.tabs(
    ["Paper -> Factor", "Explore built-in factors", "Multi-factor blend"]
)

# ----------------------------------------------------------- Paper -> Factor
with tab_research:
    st.subheader("Run the agentic pipeline on a paper")
    sample = ROOT / "examples" / "sample_papers" / "momentum.txt"
    col1, col2 = st.columns([3, 2])
    uploaded = col1.file_uploader("Upload a paper (PDF or .txt)", type=["pdf", "txt"])
    use_sample = col2.checkbox("Use bundled sample (Jegadeesh-Titman momentum)", value=True)

    if st.button("Run research pipeline", type="primary"):
        with st.spinner("Loading market data..."):
            md = _market(source, start, end, universe)

        paper_path = None
        paper_text = None
        if uploaded is not None:
            suffix = ".pdf" if uploaded.name.lower().endswith(".pdf") else ".txt"
            tmp = ROOT / "data" / "raw" / f"upload{suffix}"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(uploaded.getvalue())
            paper_path = str(tmp)
        elif use_sample:
            paper_text = sample.read_text()
        else:
            st.warning("Upload a paper or enable the sample.")
            st.stop()

        llm = None
        if not offline:
            try:
                from afr.llm import get_llm_provider

                llm = get_llm_provider()
            except Exception as e:
                st.warning(f"LLM unavailable ({e}); using heuristics.")

        from afr.llm.embeddings import get_embedding_provider

        embedder = get_embedding_provider("hashing" if offline else None)

        with st.spinner("Agents working: extract -> code -> validate -> backtest -> report..."):
            state = run_research_pipeline(
                market=md,
                paper_path=paper_path,
                paper_text=paper_text,
                llm=llm,
                embedder=embedder,
                config=BacktestConfig(cost_bps=cost_bps),
            )

        st.success(f"Done. Extracted factor: {state.definition.get('factor_name')}")
        _metrics_row(state.backtest.summary)
        _plot_equity(state.backtest)

        with st.expander("Agent log", expanded=False):
            st.code("\n".join(state.log))
        cdef, ccode = st.columns(2)
        with cdef:
            st.markdown("**Extracted definition**")
            st.json({k: v for k, v in state.definition.items() if not k.startswith("_match")})
        with ccode:
            st.markdown("**Generated implementation**")
            st.code(state.code, language="python")
        st.markdown("**Research commentary**")
        st.markdown(state.commentary)

# ----------------------------------------------------- Explore built-ins
with tab_explore:
    st.subheader("Backtest a single built-in factor")
    factor_name = st.selectbox("Factor", list_factors())
    if st.button("Backtest factor"):
        from afr.backtest import run_backtest

        md = _market(source, start, end, universe)
        fac = get_factor(factor_name)
        if not fac.available(md):
            st.error(f"'{factor_name}' needs characteristics not in '{source}' data.")
        else:
            res = run_backtest(md, fac.compute(md), BacktestConfig(cost_bps=cost_bps))
            _metrics_row(res.summary)
            _plot_equity(res)

# ---------------------------------------------------------- Multi-factor
with tab_blend:
    st.subheader("Learn a multi-factor blend with PyTorch")
    st.caption("Compares naive equal-weight vs. a differentiable Sharpe-maximizing blend.")
    if st.button("Learn blend"):
        from afr.backtest import run_backtest
        from afr.optim import WeightLearnerConfig, learn_factor_weights

        md = _market(source, start, end, universe)
        panels = {
            f: get_factor(f).compute(md) for f in list_factors() if get_factor(f).available(md)
        }
        if len(panels) < 2:
            st.error("Need >=2 available factors (synthetic source recommended).")
        else:
            with st.spinner("Training PyTorch weight learner..."):
                weights, learner = learn_factor_weights(
                    md, panels, WeightLearnerConfig(epochs=300)
                )
            st.write("**Learned weights**")
            st.bar_chart(pd.Series(weights))
            eq = run_backtest(md, combine_factors(panels), BacktestConfig(cost_bps=cost_bps))
            le = run_backtest(md, learner.composite_scores(panels), BacktestConfig(cost_bps=cost_bps))
            cc = st.columns(2)
            cc[0].metric("Equal-weight Sharpe", f"{eq.summary['sharpe']:.2f}")
            cc[1].metric("Learned Sharpe", f"{le.summary['sharpe']:.2f}",
                         delta=f"{le.summary['sharpe'] - eq.summary['sharpe']:.2f}")
            df = pd.DataFrame({"Equal-weight": eq.equity, "Learned": le.equity})
            st.line_chart(df)
