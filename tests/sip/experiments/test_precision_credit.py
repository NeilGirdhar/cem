"""Check test 11: precision credit settles the raw precision at the goal's curvature."""

import jax.numpy as jnp
import jax.random as jr
import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.emitter_credit import (
    CONFOUNDED_CURVATURE,
    CONFOUNDED_UPWARD,
    CURVATURE,
    INHERITED_CURVATURE,
    PRECISION_CREDIT_SCENARIOS,
    SHALLOW_CURVATURE,
    UNEXPERIMENTED_CURVATURE,
    UPWARD_CURVATURE,
    VARYING_GAIN,
    PrecisionCreditExperiment,
    sip_precision_credit_experiment,
)
from cem.sip.experiments.scenarios import DirectCreditScenario

_SEEDS = 2
# Where the experiment is centred, the fixed point lies within about 0.1 of the curvature in
# every seed of five.
_MATCHES = 0.15
# The per-emission rule's fixed point doubles under confounded gain, at least 2.05 in five seeds,
# and stays at least 0.37 when the goal curves upward.
_LEAK = 1.5
_UPWARD_LEAK = 0.2
# Where there are no experiments, precision shrinkage bounds the drift that the leaked quadratic
# moment causes: at most 4.8 in five seeds, against up to 42 without it.
_BOUNDED_DRIFT = 6.0


def test_precision_credit_experiment_is_registered() -> None:
    assert experiments["sip-precision-credit"] is sip_precision_credit_experiment


def test_direct_goal_curvature_is_scaled_by_gain() -> None:
    scenario = PRECISION_CREDIT_SCENARIOS[VARYING_GAIN]
    assert isinstance(scenario, DirectCreditScenario)
    sample = scenario.sample(jr.key(0))
    step = 1e-3
    value = jnp.asarray(0.7)
    second = (
        scenario.goal(value + step, sample)
        - 2 * scenario.goal(value, sample)
        + scenario.goal(value - step, sample)
    ) / step**2
    assert float(second) == pytest.approx(float(sample.gain) * scenario.goal_curvature, rel=1e-4)


@pytest.mark.usefixtures("log")
def test_precision_credit_settles_at_the_curvature() -> None:
    """Precision credit matches the curvature, from local or inherited experiments.

    Each emission's quadratic experiment is centred by the expected total variance at its
    substrate, so the fixed point matches the curvature whether or not the gain varies or reads a
    goal level that the substrate cannot see, and is zero when the goal curves upward. The
    per-emission rule leaks that level into precision. A non-controllable feature learns from its
    inherited experiments. Where there are none, the quadratic moment that the map carries across
    from experimented contexts pushes precision upward, and precision shrinkage bounds the drift.
    """
    experiment = PrecisionCreditExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    for condition in (CURVATURE, SHALLOW_CURVATURE, VARYING_GAIN, CONFOUNDED_CURVATURE):
        for score in scores[condition]:
            assert abs(score["fixed_point"] - score["curvature"]) < _MATCHES
    for condition in (UPWARD_CURVATURE, CONFOUNDED_UPWARD):
        assert all(score["fixed_point"] == 0.0 for score in scores[condition])
    assert all(score["per_emission_fixed_point"] > _LEAK for score in scores[CONFOUNDED_CURVATURE])
    assert all(
        score["per_emission_fixed_point"] > _UPWARD_LEAK for score in scores[CONFOUNDED_UPWARD]
    )
    # The instrument is in its own units, so the fitted curvature is the goal's times the
    # first-stage slope squared.
    for score in scores[INHERITED_CURVATURE]:
        scaled = score["curvature"] * score["first_stage_slope"] ** 2
        assert abs(score["fixed_point"] - scaled) < _MATCHES
    # Where the parent adds no noise, the quadratic moment that the map carries across the
    # boundary pushes precision upward, and precision shrinkage bounds how far.
    for score in scores[UNEXPERIMENTED_CURVATURE]:
        assert score["lower_fixed_point"] < score["upper_fixed_point"] < _BOUNDED_DRIFT
