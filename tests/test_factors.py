import numpy as np

from afr.factors import cross_sectional_zscore, get_factor, list_factors
from afr.factors.library import combine_factors


def test_registry():
    assert set(list_factors()) == {"momentum", "value", "quality", "low_volatility"}


def test_zscore_properties(market):
    sc = get_factor("momentum").compute(market)
    last = sc.dropna(how="all").iloc[-1].dropna()
    # Standardized cross-section ~ mean 0, std ~1.
    assert abs(float(last.mean())) < 1e-6
    assert abs(float(last.std()) - 1.0) < 0.2


def test_momentum_no_lookahead(market):
    fac = get_factor("momentum")
    sc = fac.compute(market)
    # The first lookback rows must be NaN (insufficient history).
    assert sc.iloc[:200].isna().all().all()


def test_value_requires_characteristic(market):
    fac = get_factor("value")
    assert fac.available(market)
    sc = fac.compute(market)
    assert np.isfinite(sc.iloc[-1].values).mean() > 0.5


def test_combine_factors(market):
    panels = {f: get_factor(f).compute(market) for f in list_factors() if get_factor(f).available(market)}
    comp = combine_factors(panels)
    assert comp.shape == market.prices.shape


def test_cross_sectional_zscore_handles_constant():
    import pandas as pd

    df = pd.DataFrame(np.ones((5, 4)))
    z = cross_sectional_zscore(df)
    # constant row -> std 0 -> NaN (no div by zero crash)
    assert z.isna().all().all()
