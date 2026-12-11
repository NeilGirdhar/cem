"""Check test 13: a controllable emitter tops up its experiments to the desired variance."""

import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.emitter_credit import (
    InheritedPrecisionExperiment,
    sip_inherited_precision_experiment,
)
from cem.sip.experiments.noise_generation import (
    NEGATIVE_OVERSHOOT,
    NO_INHERITED_EXPERIMENT,
    NOISE_GENERATION_SCENARIOS,
    OVERSHOOT,
    PARTIAL_TOP_UP,
    NoiseGenerationExperiment,
    sip_noise_generation_experiment,
)

_SEEDS = 2
# Each sample moment of 4096 draws lies within about 0.03 of the rule's value.
_SAMPLED = 0.1
# Shifting a message converts it to its mean and precision and back, which rounds its natural
# parameters even when the shift is zero.
_ROUNDING = 1e-12
# The precision fixed point lies within about 0.05 of the calibrated one in every seed of five.
_CALIBRATED = 0.1


def test_noise_generation_experiments_are_registered() -> None:
    assert experiments["sip-noise-generation"] is sip_noise_generation_experiment
    assert experiments["sip-inherited-precision"] is sip_inherited_precision_experiment


def test_local_draw_tops_up_to_the_desired_variance() -> None:
    """The local draw fills the gap between the desired variance and the inherited displacement.

    The same draw shifts the observation and the instrument, and neither precision. Before gain,
    the noised instrument's mean squares to max(V_desired, μ̃²_inh) on average. Where the squared
    inherited displacement exceeds the desired variance, the emitter changes neither message.
    """
    experiment = NoiseGenerationExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    for condition, seed_scores in scores.items():
        gain = NOISE_GENERATION_SCENARIOS[condition].gain
        for score in seed_scores:
            assert score["local_variance"] == pytest.approx(score["rule_variance"])
            assert score["local_variance_spread"] == 0.0
            assert abs(score["displacement_variance"] - score["rule_variance"]) < _SAMPLED
            assert abs(score["instrument_second_moment"] - score["rule_second_moment"]) < _SAMPLED
            assert score["mismatch"] == pytest.approx(0.0, abs=_ROUNDING)
            assert score["precision_change"] == pytest.approx(0.0, abs=_ROUNDING)
            assert score["gained_precision_ratio"] == pytest.approx(gain)
    for condition in (NO_INHERITED_EXPERIMENT, PARTIAL_TOP_UP):
        for score in scores[condition]:
            assert score["inherited_mean"] ** 2 < score["desired_variance"]
            assert score["rule_variance"] > 0.0
            assert score["largest_displacement"] > 0.0
    for condition in (OVERSHOOT, NEGATIVE_OVERSHOOT):
        for score in scores[condition]:
            assert score["inherited_mean"] ** 2 > score["desired_variance"]
            assert score["local_variance"] == 0.0
            # The displacement is measured through a floating-point round trip.
            assert score["largest_displacement"] == pytest.approx(0.0, abs=_ROUNDING)
            assert score["observation_change"] == pytest.approx(0.0, abs=_ROUNDING)
            assert score["instrument_change"] == pytest.approx(0.0, abs=_ROUNDING)


@pytest.mark.usefixtures("log")
def test_precision_calibrates_from_inherited_experiments() -> None:
    """Precision credit settles at the curvature when every experiment is inherited.

    The child is controllable, but every squared inherited displacement exceeds its desired
    variance, so it adds no noise. The calibrated fixed point is the curvature in the instrument's
    units, biased toward the prior by precision shrinkage.
    """
    experiment = InheritedPrecisionExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    for seed_scores in series["seed scores"].values():
        for score in seed_scores:
            assert score["local_noise_fraction"] == 0.0
            assert abs(score["fixed_point"] - score["calibrated_fixed_point"]) < _CALIBRATED
