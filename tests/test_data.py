import numpy as np
import pandas as pd

from afr.data import MarketStore, generate_synthetic_market
from afr.data.universe import get_universe


def test_synthetic_shapes_and_alignment(market):
    assert market.prices.shape[1] == 40
    assert isinstance(market.prices.index, pd.DatetimeIndex)
    # All optional panels aligned to prices.
    for panel in market.characteristics.values():
        assert panel.shape == market.prices.shape
        assert (panel.index == market.prices.index).all()


def test_no_nan_prices(market):
    assert market.prices.notna().all().all()


def test_returns_first_row_nan(market):
    r = market.returns()
    assert r.iloc[0].isna().all()
    assert np.isfinite(r.iloc[1:].values).mean() > 0.99


def test_reproducible_seed():
    a = generate_synthetic_market(n_assets=10, start="2018-01-01", end="2019-01-01", seed=42)
    b = generate_synthetic_market(n_assets=10, start="2018-01-01", end="2019-01-01", seed=42)
    assert a.prices.round(8).equals(b.prices.round(8))


def test_universe_lookup():
    assert len(get_universe("dow30")) == 30
    assert "AAPL" in get_universe("sp100_subset")


def test_store_roundtrip(tmp_path, market):
    store = MarketStore(tmp_path / "panel")
    store.write(market)
    md2 = store.read()
    # Prices recovered to numerical precision.
    common = market.prices.columns
    assert md2.prices.reindex_like(market.prices)[common].round(6).equals(
        market.prices[common].round(6)
    )
    # DuckDB SQL works.
    df = store.sql("SELECT COUNT(*) AS n FROM panel")
    assert int(df["n"].iloc[0]) > 0
