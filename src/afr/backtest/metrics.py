"""Performance metrics computed from a daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    return initial * (1.0 + returns.fillna(0.0)).cumprod()


def drawdown_series(returns: pd.Series) -> pd.Series:
    eq = equity_curve(returns)
    peak = eq.cummax()
    return eq / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def annualized_return(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    if r.empty:
        return 0.0
    return float((1.0 + r).prod() ** (periods / len(r)) - 1.0)


def annualized_vol(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    return float(returns.dropna().std() * np.sqrt(periods))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = returns.dropna() - rf / periods
    sd = r.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(r.mean() / sd * np.sqrt(periods))


def sortino_ratio(returns: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = returns.dropna() - rf / periods
    downside = r[r < 0].std()
    if downside == 0 or np.isnan(downside):
        return 0.0
    return float(r.mean() / downside * np.sqrt(periods))


def calmar_ratio(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return float(annualized_return(returns, periods) / mdd)


def hit_rate(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.empty:
        return 0.0
    return float((r > 0).mean())


def performance_summary(
    returns: pd.Series,
    rf: float = 0.0,
    periods: int = TRADING_DAYS,
    turnover: pd.Series | None = None,
) -> dict[str, float]:
    """Headline metrics as a flat dict (JSON/report friendly)."""
    r = returns.dropna()
    summary = {
        "ann_return": annualized_return(r, periods),
        "ann_volatility": annualized_vol(r, periods),
        "sharpe": sharpe_ratio(r, rf, periods),
        "sortino": sortino_ratio(r, rf, periods),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar_ratio(r, periods),
        "hit_rate": hit_rate(r),
        "skew": float(r.skew()) if len(r) > 2 else 0.0,
        "kurtosis": float(r.kurtosis()) if len(r) > 3 else 0.0,
        "total_return": float((1.0 + r).prod() - 1.0),
        "n_periods": int(len(r)),
    }
    if turnover is not None and len(turnover.dropna()):
        t = turnover.dropna()
        # Rebalances per year * mean turnover per rebalance -> annual turnover.
        rebals = len(t)
        years = max(len(r) / periods, 1e-9)
        summary["avg_turnover"] = float(t.mean())
        summary["annual_turnover"] = float(t.sum() / years)
        summary["n_rebalances"] = int(rebals)
    return summary


def factor_exposures(
    returns: pd.Series, factor_returns: pd.DataFrame, periods: int = TRADING_DAYS
) -> dict[str, float]:
    """OLS of portfolio returns on factor returns -> alpha (annualized) + betas.

    ``factor_returns`` columns are factor names (e.g. Mkt-RF, SMB, HML). If an
    ``RF`` column is present it is removed from the regressors and netted out.
    """
    df = pd.concat([returns.rename("port"), factor_returns], axis=1, sort=True).dropna()
    if df.empty or df.shape[0] < 10:
        return {}
    rf = df.pop("RF") if "RF" in df.columns else 0.0
    y = (df.pop("port") - rf).values
    X = df.values
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    out = {"alpha_ann": float(beta[0] * periods)}
    for name, b in zip(df.columns, beta[1:], strict=False):
        out[f"beta_{name}"] = float(b)
    # R^2
    resid = y - X @ beta
    ss_res = float((resid**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1e-12
    out["r_squared"] = float(1 - ss_res / ss_tot)
    return out
