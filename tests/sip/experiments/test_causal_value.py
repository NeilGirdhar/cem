"""Check test 15: purification makes the predicted return causal under confounding."""

import jax.random as jr
import numpy as np
import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.causal_value import (
    PURIFICATION,
    PURIFICATION_WITH_ADAPTIVE_UNCERTAINTY_WEIGHT,
    PURIFICATION_WITHOUT_UNCERTAINTY_LOSS,
    RECONSTRUCTION,
    CausalValueExperiment,
    sip_causal_value_experiment,
)
from cem.sip.experiments.scenarios import ConfoundedRewardScenario

_SEEDS = 2
# Reconstruction's slope lies within about 0.01 of the linear TD fixed point in every seed of five.
_TD_FIXED_POINT = 0.05
# Without the uncertainty loss, purification's slope lies within about 0.11 of the causal slope
# in every seed of five; integral purification keeps it oscillating about the effect.
_CAUSAL = 0.15
# With it, the slope stalls between 0.95 and 0.98 in every seed of five.
_STALLED = (0.85, 1.1)
# With an adaptive weight, the slope reaches 1.07 to 1.17 in every seed of five, because the
# weight settles between 0.3 and 0.9 rather than at zero.
_PARTIAL = (1.0, 1.35)


def test_causal_value_experiment_is_registered() -> None:
    assert experiments["sip-causal-value"] is sip_causal_value_experiment


def test_scenario_slopes_match_simulated_transitions() -> None:
    """Linear TD on simulated transitions settles at the fixed point; instrumenting it, at β."""
    scenario = ConfoundedRewardScenario()
    samples = scenario.samples(jr.key(0), 20_000)
    prospects = np.asarray(samples.prospects)
    current, following = prospects[:, :-1].ravel(), prospects[:, 1:].ravel()
    rewards = np.asarray(samples.rewards)[:, 1:].ravel()
    noise = np.asarray(samples.injected_noise)[:, :-1].ravel()
    difference = current - scenario.discount * following
    td_slope = (current @ rewards) / (current @ difference)
    instrumental_slope = (noise @ rewards) / (noise @ difference)
    assert td_slope == pytest.approx(scenario.td_fixed_point_slope(), abs=0.01)
    assert instrumental_slope == pytest.approx(scenario.effect, abs=0.02)


@pytest.mark.usefixtures("log")
def test_purification_reaches_the_causal_value_only_without_the_uncertainty_loss() -> None:
    """Reconstruction settles at the confounded TD fixed point; purification moves toward β.

    Without the uncertainty loss, purification reaches the prospect's causal effect. With it,
    purification stalls about halfway, and the confounding objective stays positive. An adaptive
    weight gets past the stall but not to β.
    """
    experiment = CausalValueExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    for score in scores[RECONSTRUCTION]:
        assert abs(score["learned_slope"] - score["td_fixed_point_slope"]) < _TD_FIXED_POINT
    for score in scores[PURIFICATION_WITHOUT_UNCERTAINTY_LOSS]:
        assert abs(score["learned_slope"] - score["causal_slope"]) < _CAUSAL
    low, high = _STALLED
    for score in scores[PURIFICATION]:
        assert low < score["learned_slope"] < high
    low, high = _PARTIAL
    for score in scores[PURIFICATION_WITH_ADAPTIVE_UNCERTAINTY_WEIGHT]:
        assert low < score["learned_slope"] < high
