"""Differentiable factor-weight learning in PyTorch.

Instead of hardcoding ``50% value / 50% momentum``, we *learn* the combination
weights by gradient descent on a differentiable objective:

    maximize   Sharpe(portfolio)
    minus      turnover_penalty * turnover
    minus      risk_penalty * volatility

The whole long-short pipeline is implemented as differentiable tensor ops so
gradients flow from the realized return series back to the factor weights:

    score_t      = sum_k w_k * factor_k(t)              (composite signal)
    weights_t    = softmax-style long/short on ranks    (differentiable via tanh)
    port_ret_t   = sum_i weight_{t,i} * return_{t+1,i}

We use a smooth, differentiable surrogate for the quantile long-short book: a
mean-centered ``tanh`` of the cross-sectional z-score, normalized to unit gross
exposure. This keeps the booklike structure (long winners / short losers, dollar
neutral) while remaining smooth for autograd.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from afr.data.schema import MarketData
from afr.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class WeightLearnerConfig:
    epochs: int = 300
    lr: float = 0.05
    turnover_penalty: float = 0.05
    risk_penalty: float = 0.10
    long_short_sharpness: float = 2.0
    periods_per_year: int = 252
    rebalance: str = "ME"
    l2_penalty: float = 1e-4
    seed: int = 0
    verbose: bool = False


def _zscore_torch(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-wise z-score over valid (mask) entries; invalid set to 0."""
    n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * mask).sum(dim=1, keepdim=True) / n
    centered = (x - mean) * mask
    var = (centered**2).sum(dim=1, keepdim=True) / n
    std = torch.sqrt(var + 1e-8)
    return centered / std


class FactorWeightLearner:
    """Learn non-negative-sum-constrained weights over standardized factor panels."""

    def __init__(self, config: WeightLearnerConfig | None = None):
        self.config = config or WeightLearnerConfig()
        self.weights_: dict[str, float] | None = None
        self.history_: list[dict[str, float]] = []
        self.factor_names_: list[str] = []

    # ------------------------------------------------------------------ utils
    def _prepare(
        self, md: MarketData, factor_panels: dict[str, pd.DataFrame]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        names = list(factor_panels)
        self.factor_names_ = names
        idx = md.prices.index
        cols = md.prices.columns

        # Rebalance rows only (monthly) to mirror the real backtester.
        rb = pd.Series(index=idx, data=idx).resample(self.config.rebalance).last().dropna()
        rb_dates = pd.DatetimeIndex([d for d in rb.values if d in idx])

        # Holding-period forward return: price at *next* rebalance / price now - 1.
        # This is exactly what a position opened at rebalance t earns by t+1, so the
        # learner's objective matches the actual monthly-rebalanced backtest.
        rb_prices = md.prices.reindex(index=rb_dates, columns=cols)
        rb_fwd = (rb_prices.shift(-1) / rb_prices - 1.0).values  # (T, N)

        stacked = np.stack(
            [factor_panels[n].reindex(index=rb_dates, columns=cols).values for n in names], axis=0
        )  # (F, T, N)

        F = torch.tensor(np.nan_to_num(stacked, nan=0.0), dtype=torch.float32)
        mask = torch.tensor(~np.isnan(stacked).any(axis=0), dtype=torch.float32)  # (T, N)
        ret = torch.tensor(np.nan_to_num(rb_fwd, nan=0.0), dtype=torch.float32)
        ret_mask = torch.tensor(~np.isnan(rb_fwd), dtype=torch.float32)
        return F, mask, ret, ret_mask

    def _portfolio_returns(
        self,
        F: torch.Tensor,
        mask: torch.Tensor,
        ret: torch.Tensor,
        ret_mask: torch.Tensor,
        w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Composite score (T, N) = sum_k w_k * factor_k
        composite = torch.einsum("f,ftn->tn", w, F)
        z = _zscore_torch(composite, mask)
        # Smooth long-short book: tanh of z gives long winners/short losers.
        raw_w = torch.tanh(self.config.long_short_sharpness * z) * mask
        # Demean (dollar neutral) then normalize to unit gross exposure per row.
        m = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        raw_w = raw_w - (raw_w.sum(dim=1, keepdim=True) / m) * mask
        gross = raw_w.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
        pw = raw_w / gross
        port = (pw * ret * ret_mask).sum(dim=1)
        turnover = 0.5 * (pw[1:] - pw[:-1]).abs().sum(dim=1)
        return port, turnover

    def _objective(self, port: torch.Tensor, turnover: torch.Tensor) -> tuple[torch.Tensor, dict]:
        cfg = self.config
        ann = float(np.sqrt(self._periods_per_rebalance))
        mean = port.mean()
        std = port.std() + 1e-8
        sharpe = mean / std * ann
        vol = std * ann
        to = turnover.mean() if turnover.numel() else torch.tensor(0.0)
        loss = -sharpe + cfg.risk_penalty * vol + cfg.turnover_penalty * to
        metrics = {
            "sharpe": float(sharpe.detach()),
            "vol": float(vol.detach()),
            "turnover": float(to.detach()),
            "loss": float(loss.detach()),
        }
        return loss, metrics

    # -------------------------------------------------------------------- fit
    def fit(self, md: MarketData, factor_panels: dict[str, pd.DataFrame]) -> FactorWeightLearner:
        torch.manual_seed(self.config.seed)
        F, mask, ret, ret_mask = self._prepare(md, factor_panels)
        # Rebalances per year -> annualization factor for the rebalanced series.
        n_rb = F.shape[1]
        years = max((md.prices.index[-1] - md.prices.index[0]).days / 365.25, 1e-6)
        self._periods_per_rebalance = max(n_rb / years, 1.0)

        n_factors = F.shape[0]
        theta = torch.zeros(n_factors, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=self.config.lr)

        self.history_ = []
        for epoch in range(self.config.epochs):
            opt.zero_grad()
            # Softmax keeps weights non-negative and summing to 1 (a convex combo).
            w = torch.softmax(theta, dim=0)
            port, turnover = self._portfolio_returns(F, mask, ret, ret_mask, w)
            loss, metrics = self._objective(port, turnover)
            loss = loss + self.config.l2_penalty * (theta**2).sum()
            loss.backward()
            opt.step()
            if self.config.verbose and epoch % 50 == 0:
                log.info(
                    "epoch %3d | loss %.4f sharpe %.3f vol %.3f turn %.3f",
                    epoch,
                    metrics["loss"],
                    metrics["sharpe"],
                    metrics["vol"],
                    metrics["turnover"],
                )
            self.history_.append(metrics)

        with torch.no_grad():
            w = torch.softmax(theta, dim=0)
        self.weights_ = {n: float(v) for n, v in zip(self.factor_names_, w, strict=False)}
        log.info("Learned factor weights: %s", {k: round(v, 3) for k, v in self.weights_.items()})
        return self

    def composite_scores(self, factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Apply learned weights to produce a composite score panel for backtesting."""
        if self.weights_ is None:
            raise RuntimeError("Call fit() first.")
        composite = None
        for name, w in self.weights_.items():
            contrib = factor_panels[name].fillna(0.0) * w
            composite = contrib if composite is None else composite + contrib
        return composite


def learn_factor_weights(
    md: MarketData,
    factor_panels: dict[str, pd.DataFrame],
    config: WeightLearnerConfig | None = None,
) -> tuple[dict[str, float], FactorWeightLearner]:
    """Convenience wrapper: returns (weights, fitted_learner)."""
    learner = FactorWeightLearner(config).fit(md, factor_panels)
    return learner.weights_, learner
