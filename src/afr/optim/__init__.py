"""PyTorch-based learning of factor combination weights."""

from __future__ import annotations

from afr.optim.weight_learner import (
    FactorWeightLearner,
    WeightLearnerConfig,
    learn_factor_weights,
)

__all__ = ["FactorWeightLearner", "WeightLearnerConfig", "learn_factor_weights"]
