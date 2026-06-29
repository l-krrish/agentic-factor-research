import pytest

from afr.agents.heuristics import heuristic_code, heuristic_extract
from afr.agents.sandbox import SandboxError, compile_factor_code
from afr.agents.validator import validate_factor_code
from afr.ingest import chunk_text
from afr.llm.embeddings import HashingEmbeddingProvider
from afr.rag import PaperRetriever


def test_chunker_overlap():
    text = "\n\n".join(f"Paragraph number {i} with some content." for i in range(50))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) > 0 for c in chunks)


def test_retriever_offline():
    text = (
        "Momentum is the 12-1 past return. "
        "\n\nValue uses book-to-market. "
        "\n\nQuality is profitability such as ROE."
    )
    r = PaperRetriever.from_text(text, title="t", embedder=HashingEmbeddingProvider())
    hits = r.query("profitability quality factor", k=3)
    assert len(hits) >= 1


def test_heuristic_extract_momentum():
    text = "We use a 12-1 momentum strategy of winners minus losers (Jegadeesh and Titman)."
    d = heuristic_extract(text)
    assert d["closest_builtin"] == "momentum"


def test_sandbox_blocks_imports():
    with pytest.raises(SandboxError):
        compile_factor_code("import os\ndef compute_factor(md):\n    return md.prices")


def test_sandbox_blocks_open():
    with pytest.raises(SandboxError):
        compile_factor_code("def compute_factor(md):\n    return open('x')")


def test_generated_code_validates(market):
    d = heuristic_extract("momentum 12-1 winners")
    code = heuristic_code(d)
    res = validate_factor_code(code, market)
    assert res.ok
    assert res.coverage > 0


def test_validator_rejects_non_dataframe(market):
    res = validate_factor_code("def compute_factor(md):\n    return 42", market)
    assert not res.ok
