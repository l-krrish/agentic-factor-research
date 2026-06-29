from afr.factors import get_factor, list_factors
from afr.optim import WeightLearnerConfig, learn_factor_weights


def test_weights_are_simplex(market):
    panels = {
        f: get_factor(f).compute(market) for f in list_factors() if get_factor(f).available(market)
    }
    weights, learner = learn_factor_weights(market, panels, WeightLearnerConfig(epochs=50))
    assert abs(sum(weights.values()) - 1.0) < 1e-5
    assert all(w >= -1e-6 for w in weights.values())
    # composite scores have the right shape
    comp = learner.composite_scores(panels)
    assert comp.shape == market.prices.shape


def test_training_reduces_loss(market):
    panels = {
        f: get_factor(f).compute(market) for f in list_factors() if get_factor(f).available(market)
    }
    _, learner = learn_factor_weights(market, panels, WeightLearnerConfig(epochs=80))
    losses = [h["loss"] for h in learner.history_]
    assert losses[-1] <= losses[0]
