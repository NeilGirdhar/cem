"""Check test 10's second command: where moment credit is weaker than mean credit."""

import jax.numpy as jnp
import jax.random as jr
import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.emitter_credit import (
    CURVED_GOAL,
    INHERITED_CREDIT_LIMIT_SCENARIOS,
    UNEXPERIMENTED_REGION,
    WEAK_EXPERIMENTS,
    InheritedCreditLimitsExperiment,
    sip_inherited_credit_limits_experiment,
)
from cem.sip.experiments.scenarios import InheritedCreditScenario

_SEEDS = 2
# Credit that follows its gradient lies within about 1° of it.
_ALIGNED = 4.0
# The curved goal turns moment credit about 30° from the target gradient.
_CURVED_MOMENT_MISALIGNED = 20.0
# Without upper-half experiments, both rules miss at least the upper half's share of the gradient.
_REGION_MISALIGNED = 25.0
# Mean credit makes almost no update where there are no experiments.
_ABSTAINS = 0.1
# Moment credit nearly abstains there too; the map's smoothing across the boundary leaves about
# -0.1, where ratio-form slope credit extrapolated to about -0.6.
_NEARLY_ABSTAINS = 0.25


def test_inherited_credit_limits_experiment_is_registered() -> None:
    assert experiments["sip-inherited-credit-limits"] is sip_inherited_credit_limits_experiment


def test_curved_goal_derivative_is_the_local_slope() -> None:
    scenario = InheritedCreditScenario(goal_curvature=0.5)
    sample = scenario.sample(jr.key(0))
    value = jnp.asarray(1.3)
    step = 1e-4
    numeric = (sample.goal(value + step) - sample.goal(value - step)) / (2 * step)
    assert float(sample.goal_derivative(value)) == pytest.approx(1.0 + 0.5 * 1.3)
    assert float(numeric) == pytest.approx(float(sample.goal_derivative(value)), rel=1e-6)


@pytest.mark.parametrize("condition", [WEAK_EXPERIMENTS, UNEXPERIMENTED_REGION])
def test_upper_context_changes_the_slope_and_the_experiments(condition: str) -> None:
    scenario = INHERITED_CREDIT_LIMIT_SCENARIOS[condition]
    samples = scenario.samples(jr.key(1), 100_000)
    upper = samples.context >= 0.0
    assert jnp.all(jnp.where(upper, samples.causal_effect == -1.0, samples.causal_effect == 1.0))
    lower_spread = float(jnp.std(samples.injected_noise[~upper]))
    upper_spread = float(jnp.std(samples.injected_noise[upper]))
    assert lower_spread == pytest.approx(1.0, abs=0.02)
    assert upper_spread == pytest.approx(scenario.upper_noise_scale, abs=0.01)


@pytest.mark.usefixtures("log")
def test_moment_credit_misses_within_substrate_slopes_and_abstains_without_experiments() -> None:
    """Mean credit follows a curved goal; neither rule recovers an unexperimented half.

    A curved goal's slope varies with the part of the value that the substrate cannot see, so the
    moment map's substrate average loses the slope's covariance with the pullback. Where the parent
    injects little or no noise, both rules make almost no update.
    """
    experiment = InheritedCreditLimitsExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    scores = plotter.plotted_series(experiment.runs({}))["seed scores"]
    for score in scores[CURVED_GOAL]:
        assert score["target"]["angle"] < _ALIGNED
        assert score["moment"]["angle"] > _CURVED_MOMENT_MISALIGNED
    for condition in (WEAK_EXPERIMENTS, UNEXPERIMENTED_REGION):
        for score in scores[condition]:
            assert score["target"]["angle"] > _REGION_MISALIGNED
            assert score["moment"]["angle"] > _REGION_MISALIGNED
            assert abs(score["upper_mean"]) < _ABSTAINS
            assert abs(score["upper_moment"]) < _NEARLY_ABSTAINS
