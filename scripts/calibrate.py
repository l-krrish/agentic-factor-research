"""Calibrate synthetic-market premia so each long-short factor earns a target
annualized return (~10%). Run: python scripts/calibrate.py

Because each premium enters returns approximately linearly, we measure the
factor's realized return at a probe magnitude (with other premia off) and scale.
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from afr.backtest import BacktestConfig, run_backtest
from afr.data import generate_synthetic_market
from afr.factors import get_factor

FACTOR_TO_PREMIUM = {
    "momentum": "momentum",
    "value": "value",
    "quality": "quality",
    "low_volatility": "low_vol",
}
TARGET_ANN_RETURN = 0.10
PROBE = 0.0006


def realized_return(factor_name: str, premium_key: str, magnitude: float) -> float:
    premia = {"value": 0.0, "quality": 0.0, "low_vol": 0.0, "momentum": 0.0}
    premia[premium_key] = magnitude
    md = generate_synthetic_market(start="2010-01-01", end="2023-12-31", premia=premia)
    sc = get_factor(factor_name).compute(md)
    res = run_backtest(md, sc, BacktestConfig())
    return res.summary["ann_return"]


def main() -> None:
    solved = {}
    for factor_name, premium_key in FACTOR_TO_PREMIUM.items():
        r = realized_return(factor_name, premium_key, PROBE)
        scale = TARGET_ANN_RETURN / r if r > 1e-6 else float("nan")
        solved[premium_key] = PROBE * scale
        print(f"{factor_name:16s} probe_ret={100*r:5.1f}%  -> kappa={PROBE*scale:.6f}")

    print("\nSuggested premia dict:")
    print(solved)

    print("\n--- Verification (all premia together) ---")
    md = generate_synthetic_market(start="2010-01-01", end="2023-12-31", premia=solved)
    for factor_name in FACTOR_TO_PREMIUM:
        sc = get_factor(factor_name).compute(md)
        s = run_backtest(md, sc, BacktestConfig()).summary
        print(
            f"{factor_name:16s} Sharpe={s['sharpe']:5.2f} "
            f"AnnRet={100*s['ann_return']:6.1f}% Vol={100*s['ann_volatility']:5.1f}% "
            f"MDD={100*s['max_drawdown']:6.1f}%"
        )


if __name__ == "__main__":
    main()
