---
title: Agentic AI Factor Research Platform
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.58.0
app_file: app/streamlit_app.py
pinned: false
license: mit
---

# Agentic AI Factor Research Platform

> Upload a finance research paper -> an LLM agent extracts the factor, generates a
> vectorized implementation, validates it in a sandbox, backtests it as a
> dollar-neutral long-short portfolio, and writes a performance report.

This is a single flagship project that mirrors a real quantitative-research
pipeline. It demonstrates **agentic AI**, **RAG/LLM workflows**, **factor
investing**, **vectorized backtesting**, **PyTorch**, and **data engineering**
(Parquet + DuckDB + Polars) end to end.

The quant core runs **fully offline with no API keys**. The agentic layer plugs
into **Azure OpenAI** (default), public **OpenAI**, or local **Ollama**.

---

## What it does

```mermaid
flowchart TD
    PDF[Paper PDF or text] --> Ingest[Parse and chunk - PyMuPDF]
    Ingest --> Embed[Embed -> FAISS]
    Embed --> RAG[Retriever]
    RAG --> Extractor[Extractor Agent: factor definition JSON]
    Extractor --> Coder[Coder Agent: generate compute_factor code]
    Coder --> Validator[Validator Agent: sandbox run + schema checks]
    Validator -->|fail, retry with hint| Coder
    Validator -->|pass| Backtest[Vectorized long-short backtest]
    Backtest --> Metrics[Sharpe / Drawdown / Turnover / Exposures]
    Metrics --> Optim[PyTorch differentiable weight learner]
    Optim --> Report[Report Agent -> Markdown / HTML]
    Report --> UI[Streamlit dashboard]
```

The agent graph is implemented with **LangGraph** (with an equivalent sequential
fallback). The `validate -> code` edge is a self-correcting loop: failed code is
fed back to the coder with the error as a hint; after exhausting retries the
pipeline falls back to a verified built-in template so it always completes.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate

# Quant core only (offline, no keys):
pip install -e .

# Everything (agents + Streamlit app + dev tools):
pip install -e ".[agents,app,dev]"

# Run the full offline demo (data -> factors -> PyTorch blend -> agent -> report):
python examples/run_demo.py

# Launch the web app:
streamlit run app/streamlit_app.py
```

### CLI

```bash
afr factors                                   # list built-in factors
afr backtest --factor momentum                # backtest one factor
afr research --paper examples/sample_papers/momentum.txt --offline
afr research --paper my_paper.pdf             # uses the LLM configured in .env
```

---

## Configuring the LLM (Azure OpenAI by default)

Copy `.env.example` to `.env` and fill in your Azure deployment:

```bash
AFR_LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_API_VERSION=2024-06-01
AZURE_OPENAI_CHAT_DEPLOYMENT=<your-chat-deployment-name>
AZURE_OPENAI_EMBED_DEPLOYMENT=<your-embeddings-deployment-name>
```

Switch backends by changing `AFR_LLM_PROVIDER` to `openai` or `ollama`. The rest
of the code never changes - everything goes through `afr.llm.get_llm_provider()`.
Without any provider, the pipeline automatically uses heuristic extraction +
template code so it still runs (great for demos and CI).

---

## Sample results (offline synthetic data)

The bundled simulator generates a market with genuine, regime-switching factor
premia, so backtests are realistic (not toy numbers). From `python examples/run_demo.py`:

| Factor | Sharpe | Ann. Return | Ann. Vol | Max DD | Turnover/yr |
|---|---|---|---|---|---|
| Momentum (12-1) | 1.13 | 12.7% | 9.2% | -11.9% | 2.5x |
| Quality | 1.05 | 10.7% | 8.1% | -14.2% | 0.0x |
| Low volatility | 0.75 | 8.4% | 8.5% | -22.5% | 1.1x |
| Value | 0.59 | 7.0% | 8.6% | -19.8% | 0.1x |
| **Equal-weight blend** | **1.86** | 19.0% | 8.5% | -8.6% | - |
| **PyTorch-learned blend** | **2.01** | 20.3% | - | -10.6% | - |

The learned multi-factor blend beats naive equal weighting by maximizing a
**differentiable Sharpe ratio** with turnover and risk penalties.

> These are in-sample results on synthetic data, used to validate the machinery.
> Point `--source yfinance` at real tickers for live prices (note: free data has
> no point-in-time fundamentals, so value/quality need supplied characteristics).

---

## Design highlights

- **No look-ahead bias.** Factor scores on date `t` use only data up to `t`; the
  engine earns `weights.shift(1) * returns`. A dedicated test feeds the engine
  next-day returns and asserts the Sharpe stays bounded.
- **Vectorized backtest.** Monthly rebalancing, dollar-neutral quantile
  long-short books, turnover-based transaction costs - all vectorized pandas, no
  per-day Python loop.
- **Data engineering.** Wide panels are stored as long, partitioned **Parquet**;
  queried via **DuckDB** SQL and **Polars** lazy scans (`afr.data.store`).
- **Safe code execution.** LLM-generated factor code runs in a restricted
  namespace (no `import os`, `open`, `eval`, network) with output schema checks.
- **PyTorch.** `afr.optim.weight_learner` learns factor weights by gradient
  descent on a differentiable long-short objective.

---

## Project layout

```
src/afr/
  config.py            # env-driven settings (.env)
  data/                # loaders (synthetic, yfinance, Ken French), schema, store (Parquet/DuckDB)
  factors/             # base interface + library (momentum, value, quality, low-vol)
  backtest/            # engine, portfolio construction, metrics
  optim/               # PyTorch differentiable Sharpe weight learner
  ingest/              # PDF/text loading + chunking
  rag/                 # FAISS vector store + retriever
  llm/                 # pluggable chat + embedding providers (Azure/OpenAI/Ollama)
  agents/              # extractor, coder, validator (sandbox), report, LangGraph pipeline
  report/              # Jinja2 + matplotlib report builder
  cli.py               # `afr` command-line entry point
app/streamlit_app.py   # web UI
examples/run_demo.py   # one-command offline demo
scripts/calibrate.py   # premia calibration utility
tests/                 # pytest suite (data, factors, backtest, optim, agents, pipeline)
```

---

## Testing & linting

```bash
pytest          # 29 tests: data, factors, backtest, optimizer, sandbox, RAG, full pipeline
ruff check src tests examples app scripts
```

---

## Deploy to Hugging Face Spaces

This repo is Spaces-ready (note the YAML header at the top of this README and
`app_file: app/streamlit_app.py`).

1. Create a new Space at https://huggingface.co/new-space -> SDK: **Streamlit**.
2. Push this project to the Space's git remote:
   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```
   (Or upload the files via the web UI.)
3. In the Space: **Settings -> Variables and secrets**, add your Azure keys as
   **Secrets** (they are injected as environment variables the app reads):
   `AFR_LLM_PROVIDER=azure`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
   `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_CHAT_DEPLOYMENT`,
   `AZURE_OPENAI_EMBED_DEPLOYMENT`.
4. The Space builds from `requirements.txt` and launches the app automatically.

Without secrets, the Space still runs in offline/heuristic mode (no LLM calls).
If the free CPU tier runs out of memory building PyTorch, deploy via Docker
instead (Render/Railway/Fly.io) using the same `requirements.txt`.

## Notes & limitations

- Free market data (yfinance) has no point-in-time fundamentals; value/quality on
  real data require supplying `book_to_market` / `roe` characteristics.
- The sandbox is a pragmatic guard for a research tool, not a hardened
  multi-tenant jail. Treat generated code as untrusted input.
- Synthetic backtests are for validating the pipeline; they are not investment advice.

## License

MIT
