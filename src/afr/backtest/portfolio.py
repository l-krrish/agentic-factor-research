"""Portfolio construction: turn cross-sectional scores into target weights."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _row_quantile_weights(
    scores_row: pd.Series, quantile: float, dollar_neutral: bool, long_only: bool
) -> pd.Series:
    valid = scores_row.dropna()
    n = len(valid)
    weights = pd.Series(0.0, index=scores_row.index)
    if n < 5:
        return weights

    k = max(int(np.floor(n * quantile)), 1)
    ranked = valid.sort_values(ascending=False)
    longs = ranked.index[:k]

    if long_only:
        weights.loc[longs] = 1.0 / k
        return weights

    shorts = ranked.index[-k:]
    weights.loc[longs] = 0.5 / k
    weights.loc[shorts] = -0.5 / k
    if dollar_neutral:
        # already +0.5 long / -0.5 short => net 0, gross 1
        pass
    return weights


def quantile_long_short_weights(
    scores: pd.DataFrame,
    quantile: float = 0.2,
    *,
    dollar_neutral: bool = True,
    long_only: bool = False,
) -> pd.DataFrame:
    """Form long-short quantile weights for each row of ``scores``.

    Top ``quantile`` of names go long (total +0.5), bottom go short (total -0.5),
    giving a dollar-neutral book with gross exposure 1.0. With ``long_only`` the
    top quantile is equal-weighted to a fully-invested long book.
    """
    rows = {
        date: _row_quantile_weights(scores.loc[date], quantile, dollar_neutral, long_only)
        for date in scores.index
    }
    return pd.DataFrame(rows).T.reindex(columns=scores.columns).fillna(0.0)
