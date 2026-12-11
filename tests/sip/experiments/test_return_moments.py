"""Check test 14: the TD-error circuit predicts a Markov chain's return moments."""

import jax.random as jr
import numpy as np
import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.return_moments import (
    ADAPTIVE_UNCERTAINTY_WEIGHT,
    WITH_UNCERTAINTY_LOSS,
    WITHOUT_UNCERTAINTY_LOSS,
    ReturnMomentsExperiment,
    sip_return_moments_experiment,
)
from cem.sip.experiments.scenarios import MarkovRewardScenario

_SEEDS = 2
# The largest mean error over states is at most 0.13 in every seed of five.
_MEAN_ERROR = 0.2
# Without the uncertainty loss, every predicted variance lies within 2.2% of the return variance
# in every seed of five.
_CALIBRATED = 0.05
# With it, every predicted variance lies within 4.5% of the fixed point in every seed of five.
_FIXED_POINT = 0.1
# The fixed point puts the variance at about 30% of the return variance.
_SHRUNK = 0.4
# The adaptive weight falls to between 0.0003 and 0.0027 in every seed of five.
_VANISHED = 0.01
# Certain-zero instruments keep both witnesses at zero.
_INACTIVE = 1e-6


def test_return_moments_experiment_is_registered() -> None:
    assert experiments["sip-return-moments"] is sip_return_moments_experiment


def test_scenario_moments_match_simulated_returns() -> None:
    """The Bellman solutions match returns simulated over long trajectories."""
    scenario = MarkovRewardScenario(steps=60)
    samples = scenario.samples(jr.key(0), 40_000)
    states = np.asarray(samples.states)
    discounts = scenario.discount ** np.arange(scenario.steps)
    returns = np.asarray(samples.rewards)[:, 1:] @ discounts
    for state, (mean, variance) in enumerate(
        zip(scenario.return_means(), scenario.return_variances(), strict=True)
    ):
        start = returns[states[:, 0] == state]
        assert start.mean() == pytest.approx(mean, abs=0.05)
        assert start.var() == pytest.approx(variance, rel=0.05)


def test_penalized_variances_shrink_toward_zero() -> None:
    scenario = MarkovRewardScenario()
    variances = scenario.return_variances()
    assert np.allclose(scenario.penalized_variances(0.0), variances)
    light = scenario.penalized_variances(0.1)
    heavy = scenario.penalized_variances(1.0)
    assert np.all(heavy < light)
    assert np.all(light < variances)


@pytest.mark.usefixtures("log")
def test_uncertainty_loss_shrinks_calibrated_variance_to_its_fixed_point() -> None:
    """The circuit calibrates the return's moments, and the uncertainty loss shrinks the variance.

    Without the uncertainty loss, the predicted mean and variance match the return's at every
    state. With it, the mean stays calibrated, and the variance settles at the fixed point that
    the loss's downward pressure predicts, well below the return variance. An adaptive weight
    falls to zero, so the variance matches the return variance.
    """
    experiment = ReturnMomentsExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    for seed_scores in scores.values():
        for score in seed_scores:
            assert score["mean_error"] < _MEAN_ERROR
            assert abs(score["confounding_objective"]) < _INACTIVE
    for score in scores[WITHOUT_UNCERTAINTY_LOSS]:
        assert score["variance_error"] < _CALIBRATED
    for score in scores[WITH_UNCERTAINTY_LOSS]:
        assert score["fixed_point_error"] < _FIXED_POINT
        assert score["variance_ratio"] < _SHRUNK
    for score in scores[ADAPTIVE_UNCERTAINTY_WEIGHT]:
        assert score["variance_error"] < _CALIBRATED
        assert score["final_uncertainty_weight"] < _VANISHED
