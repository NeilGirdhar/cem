"""Check test 12: whether credit recovers the full effect of a weight that two steps share."""

import jax.random as jr
import pytest
from tjax import create_streams

from cem.commands.registry import experiments
from cem.sip.experiments.emitter_credit import (
    SHARED_PARAMETER_SCENARIOS,
    SHARED_WEIGHT,
    STEP_HIDDEN,
    STEP_IN_SUBSTRATE,
    SharedParameterExperiment,
    SharedParameterModel,
    sip_shared_parameter_credit_experiment,
)

_SEEDS = 2
# Every update lies within about 0.1 of its expected value in every seed of five.
_MATCHES = 0.15
_SHARED_BIAS = "layers[0].bias"


def test_shared_parameter_credit_experiment_is_registered() -> None:
    assert experiments["sip-shared-parameter-credit"] is sip_shared_parameter_credit_experiment


def test_shared_weight_has_unit_effect() -> None:
    for scenario in SHARED_PARAMETER_SCENARIOS.values():
        assert scenario.causal_effect() == 1.0


@pytest.mark.usefixtures("log")
def test_shared_parameter_credit_needs_the_step_in_the_substrate() -> None:
    """Moment credit recovers the shared weight's effect only when the substrate shows the step.

    Each emission's credit is pulled back through its own step's map, so the steps' updates to the
    weight have opposite signs. When the substrate reveals the step, the goal moment map fits each
    step's moment, 2 and 1, and the updates sum to the causal gradient. When it does not, the map
    fits their average at both steps, and the updates cancel. Retaining each step's pullback until
    the goal arrives recovers the effect either way, and summing the contributions before pulling
    them back through the final step's map gives -3. A bias that both steps share moves both raw
    means the same way, so every rule recovers its effect, 3.
    """
    experiment = SharedParameterExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    names = SharedParameterModel.create(
        SHARED_PARAMETER_SCENARIOS[STEP_IN_SUBSTRATE],
        streams=create_streams({"parameters": jr.key(0)}),
    ).parameter_names()
    weight = names.index(SHARED_WEIGHT)
    bias = names.index(_SHARED_BIAS)
    for condition, seed_scores in scores.items():
        scenario = SHARED_PARAMETER_SCENARIOS[condition]
        for score in seed_scores:
            causal = score["causal_gradient"]
            # The content is a precise observation of the step's sign, so the raw mean's
            # derivative with respect to the weight is slightly below one in magnitude.
            jacobian = causal[weight] / scenario.causal_effect()
            assert causal[bias] == pytest.approx(3.0)
            assert abs(score["retained_credit_sum"][weight] - causal[weight]) < _MATCHES
            assert abs(score["final_pullback_credit"][weight] + 3.0 * jacobian) < _MATCHES
            for update in ("moment_credit_sum", "retained_credit_sum", "final_pullback_credit"):
                assert abs(score[update][bias] - causal[bias]) < _MATCHES
    for score in scores[STEP_IN_SUBSTRATE]:
        assert score["goal_moments"] == pytest.approx([2.0, 1.0], abs=_MATCHES)
        assert abs(score["moment_credit_sum"][weight] - score["causal_gradient"][weight]) < _MATCHES
    for score in scores[STEP_HIDDEN]:
        first, second = score["goal_moments"]
        assert first == pytest.approx(second)
        assert first == pytest.approx(1.5, abs=_MATCHES)
        assert score["moment_credit_sum"][weight] == pytest.approx(0.0, abs=1e-6)
