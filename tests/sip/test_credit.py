from collections.abc import Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from efax import NormalNP
from jax import tree
from tjax import JaxRealArray, RngStream

from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import Credit, CreditEmission, CreditOutputs, predictor_substrate
from cem.sip.emitter import Emitter
from cem.sip.messages import InstrumentedMessage

from .tools import _clone, _message

# Larger than sampling error in the mean of 4096 recorded weight cotangents.
_NONZERO_MEAN = 0.5


def _baseline_projection(
    substrate_dim: int, streams: Mapping[str, RngStream], *, out_features: int = 1
) -> GaussianNeuralProjection:
    return GaussianNeuralProjection.create(
        in_features=substrate_dim,
        out_features=out_features,
        hidden_features=(),
        streams=streams,
    )


def _credit(substrate_dim: int, streams: Mapping[str, RngStream], *, channels: int = 1) -> Credit:
    return Credit.create(
        _baseline_projection(substrate_dim, streams),
        _baseline_projection(substrate_dim, streams),
        _baseline_projection(substrate_dim, streams, out_features=channels),
    )


def _predictor(observation_mean: float, instrument_mean: float) -> InstrumentedMessage:
    """Return a one-component predictor with unit-precision observation and instrument."""
    return InstrumentedMessage(
        observation=_message(jnp.asarray([observation_mean]), jnp.ones(1)),
        instrument=_message(jnp.asarray([instrument_mean]), jnp.ones(1)),
    )


def _emit(
    credit: Credit,
    *,
    inst_mean: JaxRealArray,
    inst_precision: JaxRealArray | None = None,
    gain: JaxRealArray | None = None,
    raw_mean: JaxRealArray | None = None,
    raw_precision: JaxRealArray | None = None,
    predictor: InstrumentedMessage | None = None,
) -> CreditEmission:
    n = inst_mean.shape[0]
    ones = jnp.ones(n)
    return credit.emit(
        gain_observation=_message(ones if gain is None else gain, ones),
        noised_instrument=_message(inst_mean, ones if inst_precision is None else inst_precision),
        predictor=_predictor(0.0, 0.0) if predictor is None else predictor,
        raw_observation=_message(
            jnp.zeros(n) if raw_mean is None else raw_mean,
            ones if raw_precision is None else raw_precision,
        ),
    )


def _mean_output(projection: GaussianNeuralProjection, substrate: NormalNP) -> JaxRealArray:
    """Recover a baseline the way Credit does, so tests do not depend on NPN init."""
    message = projection.infer(substrate)
    return message.mean_times_precision[0] / (-2 * message.negative_half_precision[0])


def test_credit_starts_with_nothing_retained(streams: Mapping[str, RngStream]) -> None:
    credit = _credit(2, streams)
    lag_filter = credit.lag_filter.value
    retained = lag_filter.value(eqx.nn.State(credit).get(credit.state_index))
    assert jnp.allclose(retained.weight, 0.0)
    assert jnp.allclose(retained.quadratic_cost, 0.0)
    assert jnp.allclose(retained.predictor_substrate.negative_half_precision, jnp.zeros(2))


def test_predictor_substrate_subtracts_the_instrument_mean() -> None:
    """The substrate shifts each observation mean by its instrument's and keeps its precision."""
    predictor = InstrumentedMessage(
        observation=_message(jnp.asarray([1.5, -0.5, 2.0]), jnp.asarray([4.0, 0.5, 2.0])),
        instrument=_message(jnp.asarray([0.5, 1.0, 3.0]), jnp.asarray([2.0, 1.0, 0.0])),
    )
    substrate = predictor_substrate(predictor).to_precision_parametrization()
    # The third instrument is absent, so it subtracts nothing.
    assert jnp.allclose(substrate.mean, jnp.asarray([1.0, -1.5, 2.0]))
    assert jnp.allclose(substrate.precision, jnp.asarray([4.0, 0.5, 2.0]))


def test_emit_records_contributions(streams: Mapping[str, RngStream]) -> None:
    credit = _credit(1, streams)
    inst_mean = jnp.asarray([2.0, -3.0])
    inst_precision = jnp.asarray([0.5, 4.0])
    gain = jnp.asarray([1.0, 0.5])
    raw_mean = jnp.asarray([1.0, -2.0])
    raw_precision = jnp.asarray([0.25, 0.75])

    emission = _emit(
        credit,
        inst_mean=inst_mean,
        inst_precision=inst_precision,
        gain=gain,
        raw_mean=raw_mean,
        raw_precision=raw_precision,
        predictor=_predictor(1.25, 0.5),
    )

    # Gain enters the precision contribution, the cost, and the shrinkage weight once.
    assert jnp.allclose(emission.retained.linear_experiment, inst_precision * inst_mean)
    assert jnp.allclose(emission.precision_contribution, -0.5 * gain * jnp.square(inst_mean))
    assert jnp.allclose(
        emission.retained.quadratic_cost,
        0.5 * jnp.sum(raw_precision * gain * jnp.square(inst_mean)),
    )
    assert jnp.allclose(emission.shrinkage_cotangent, -raw_mean * gain * raw_precision)
    assert jnp.allclose(emission.retained.predictor_substrate.mean(), 0.75)


def test_residuals_use_the_previous_emission(streams: Mapping[str, RngStream]) -> None:
    """Both residuals use the substrate and cost of the emission one step before the goal."""
    credit = _credit(1, streams, channels=2)
    inst_mean = jnp.asarray([1.0, 2.0])
    raw_precision = jnp.asarray([3.0, 0.5])
    first_predictor = _predictor(0.7, 0.2)
    later_predictor = _predictor(-0.4, 0.3)

    state, _ = credit.credit(
        eqx.nn.State(credit),
        _emit(credit, inst_mean=inst_mean, raw_precision=raw_precision, predictor=first_predictor),
        jnp.asarray(0.0),
    )
    emission = _emit(credit, inst_mean=jnp.zeros(2), predictor=later_predictor)
    goal = jnp.asarray(4.0)

    def residuals(target: JaxRealArray) -> tuple[JaxRealArray, JaxRealArray]:
        _, outputs = credit.credit(_clone(state), emission, target)
        return outputs.baseline_goal_residual, outputs.quadratic_goal_residual

    substrate = predictor_substrate(first_predictor)
    goal_baseline = _mean_output(credit.goal_baseline_map, substrate)
    cost_baseline = _mean_output(credit.quadratic_cost_baseline_map, substrate)
    cost = 0.5 * jnp.sum(raw_precision * jnp.square(inst_mean))
    baseline_residual, quadratic_residual = residuals(goal)
    assert jnp.allclose(baseline_residual, goal - goal_baseline)
    assert jnp.allclose(quadratic_residual, goal - goal_baseline + cost - cost_baseline)
    # Both residuals scale recorded cotangents, so neither passes gradients to the goal.
    assert all(jnp.allclose(gradient, 0.0) for gradient in jax.jacobian(residuals)(goal))


def test_baseline_losses_train_only_their_baseline_maps(
    streams: Mapping[str, RngStream],
) -> None:
    """The goal baseline fits the goal, the cost baseline fits the cost, and inputs stay fixed."""
    n = 1
    credit = _credit(1, streams)
    predictor = _predictor(1.0, 0.25)
    raw = _message(jnp.zeros(n), jnp.ones(n))

    def losses(
        inputs: tuple[Credit, InstrumentedMessage, NormalNP],
    ) -> tuple[JaxRealArray, JaxRealArray]:
        circuit, predictor_message, raw_observation = inputs
        state = eqx.nn.State(circuit)
        for goal in (0.0, 1.0):
            emission = circuit.emit(
                gain_observation=_message(jnp.ones(n), jnp.ones(n)),
                noised_instrument=_message(jnp.ones(n), jnp.ones(n)),
                predictor=predictor_message,
                raw_observation=raw_observation,
            )
            state, outputs = circuit.credit(state, emission, jnp.asarray(goal))
        return outputs.goal_baseline_loss, outputs.quadratic_cost_loss

    def goal_loss(inputs: tuple[Credit, InstrumentedMessage, NormalNP]) -> JaxRealArray:
        return losses(inputs)[0]

    def cost_loss(inputs: tuple[Credit, InstrumentedMessage, NormalNP]) -> JaxRealArray:
        return losses(inputs)[1]

    for loss, trained, untrained in (
        (goal_loss, "goal_baseline_map", "quadratic_cost_baseline_map"),
        (cost_loss, "quadratic_cost_baseline_map", "goal_baseline_map"),
    ):
        credit_gradient, predictor_gradient, raw_gradient = eqx.filter_grad(loss)(
            (credit, predictor, raw)
        )
        assert jnp.any(getattr(credit_gradient, trained).layers[-1].bias.value != 0)
        assert all(
            jnp.allclose(leaf, 0.0) for leaf in tree.leaves(getattr(credit_gradient, untrained))
        )
        assert all(
            jnp.allclose(leaf, 0.0) for leaf in tree.leaves((predictor_gradient, raw_gradient))
        )


def test_first_goal_trains_nothing(streams: Mapping[str, RngStream]) -> None:
    """A goal that follows no emission leaves the baseline and goal moment maps untrained."""
    credit = _credit(1, streams)
    initial_state = eqx.nn.State(credit)

    def loss(circuit: Credit) -> JaxRealArray:
        emission = _emit(circuit, inst_mean=jnp.ones(1))
        _, outputs = circuit.credit(initial_state, emission, jnp.asarray(3.0))
        return outputs.goal_baseline_loss + outputs.quadratic_cost_loss + outputs.goal_moment_loss

    value, gradient = eqx.filter_value_and_grad(loss)(credit)
    assert jnp.allclose(value, 0.0)
    assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves(gradient))


def test_moment_contribution_gates_the_estimated_moment_by_gain(
    streams: Mapping[str, RngStream],
) -> None:
    """Moment credit is the gain times the moment estimated from this emission's substrate."""
    credit = _credit(1, streams, channels=2)
    predictor = _predictor(0.7, 0.2)
    gain = jnp.asarray([0.5, 2.0])
    emission = _emit(credit, inst_mean=jnp.asarray([1.0, -3.0]), gain=gain, predictor=predictor)
    moment = credit.goal_moment_map.infer(predictor_substrate(predictor)).mean()
    assert jnp.allclose(emission.moment_contribution, gain * moment)
    # The instrument does not enter moment credit.
    other = _emit(credit, inst_mean=jnp.asarray([4.0, 0.0]), gain=gain, predictor=predictor)
    assert jnp.allclose(other.moment_contribution, emission.moment_contribution)


def test_goal_moment_fit_predicts_the_experiment_times_the_residual(
    streams: Mapping[str, RngStream],
) -> None:
    """The gated moment predicts each channel's linear experiment times the goal residual.

    The experiment and the gain come from the emission that the goal follows, the experiment is
    the instrument's mean times its precision, and the loss trains only the goal moment map.
    """
    credit = _credit(1, streams, channels=2)
    inst_mean = jnp.asarray([1.0, -2.0])
    inst_precision = jnp.asarray([0.5, 4.0])
    gain = jnp.asarray([0.5, 2.0])
    predictor = _predictor(0.7, 0.2)
    first = _emit(
        credit, inst_mean=inst_mean, inst_precision=inst_precision, gain=gain, predictor=predictor
    )
    later = _emit(credit, inst_mean=jnp.zeros(2), predictor=_predictor(-0.4, 0.3))
    goal = jnp.asarray(4.0)

    def outputs(circuit: Credit) -> CreditOutputs:
        state, _ = circuit.credit(eqx.nn.State(circuit), first, jnp.asarray(0.0))
        return circuit.credit(state, later, goal)[1]

    substrate = predictor_substrate(predictor)
    moment = credit.goal_moment_map.infer(substrate).mean()
    residual = outputs(credit).baseline_goal_residual
    target = inst_precision * inst_mean * residual
    expected = 0.5 * jnp.sum(jnp.square(gain * moment - target))
    assert jnp.allclose(outputs(credit).goal_moment_loss, expected)

    gradient = eqx.filter_grad(lambda circuit: outputs(circuit).goal_moment_loss)(credit)
    assert jnp.any(gradient.goal_moment_map.layers[-1].bias.value != 0)
    for untrained in (gradient.goal_baseline_map, gradient.quadratic_cost_baseline_map):
        assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves(untrained))


def test_zero_gain_teaches_the_goal_moment_map_nothing(streams: Mapping[str, RngStream]) -> None:
    """A gated prediction is zero at zero gain, so that emission gives the map no gradient."""
    credit = _credit(1, streams)
    predictor = _predictor(0.7, 0.2)
    first = _emit(credit, inst_mean=jnp.ones(1), gain=jnp.zeros(1), predictor=predictor)
    later = _emit(credit, inst_mean=jnp.zeros(1), predictor=_predictor(-0.4, 0.3))

    def loss(circuit: Credit) -> JaxRealArray:
        state, _ = circuit.credit(eqx.nn.State(circuit), first, jnp.asarray(0.0))
        return circuit.credit(state, later, jnp.asarray(4.0))[1].goal_moment_loss

    gradient = eqx.filter_grad(loss)(credit)
    assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves(gradient.goal_moment_map))


def test_quadratic_cost_applies_only_to_the_next_goal(streams: Mapping[str, RngStream]) -> None:
    credit = _credit(1, streams)
    lag_filter = credit.lag_filter.value
    raw_precision = jnp.asarray([3.0])

    state, _ = credit.credit(
        eqx.nn.State(credit),
        _emit(credit, inst_mean=jnp.asarray([2.0]), raw_precision=raw_precision),
        jnp.asarray(0.0),
    )
    first_cost = lag_filter.value(state.get(credit.state_index)).quadratic_cost
    assert jnp.allclose(first_cost, 6.0)

    # An emission with no displacement replaces the cost rather than adding to it.
    state, _ = credit.credit(
        state,
        _emit(credit, inst_mean=jnp.zeros(1), raw_precision=raw_precision),
        jnp.asarray(0.0),
    )
    second_cost = lag_filter.value(state.get(credit.state_index)).quadratic_cost
    assert jnp.allclose(second_cost, 0.0)


def _with_affine(
    projection: GaussianNeuralProjection, weight: float, bias: float
) -> GaussianNeuralProjection:
    (layer,) = projection.layers
    projection = eqx.tree_at(
        lambda p: p.layers[0].weight.value, projection, jnp.full_like(layer.weight.value, weight)
    )
    return eqx.tree_at(
        lambda p: p.layers[0].bias.value, projection, jnp.full_like(layer.bias.value, bias)
    )


def _echo_emissions(emitter: Emitter, draws: JaxRealArray) -> CreditEmission:
    """Emit once per upstream draw that the feature echoes, and return each credit record.

    The feature's content, its parent's observation, and its parent's instrument all carry the
    draw precisely.
    """

    def precise(value: JaxRealArray) -> NormalNP:
        return _message(value[jnp.newaxis], jnp.asarray([1e4]))

    def recorded(draw: JaxRealArray) -> CreditEmission:
        _, emission = emitter.emit(
            eqx.nn.State(emitter),
            jr.key(0),
            observation_content=precise(draw),
            predictor=InstrumentedMessage(precise(draw), precise(draw)),
            gain_observation=None,
        )
        return emission.credit_emission

    return jax.vmap(recorded)(draws)


def _credit_outputs(
    circuit: Credit, emissions: CreditEmission, goals: JaxRealArray
) -> CreditOutputs:
    """Return each emission's credit outputs when the goal that follows it arrives."""

    def one(emission: CreditEmission, goal: JaxRealArray) -> CreditOutputs:
        state, _ = circuit.credit(eqx.nn.State(circuit), emission, jnp.asarray(0.0))
        _, outputs = circuit.credit(state, emission, goal)
        return outputs

    return jax.vmap(one)(emissions, goals)


def test_goal_offset_moves_per_emission_credit_but_not_the_moment_targets(
    streams: Mapping[str, RngStream],
) -> None:
    """An inherited draw lets a goal offset into per-emission credit but not into moment credit.

    A non-controllable feature echoes a standard normal upstream draw A, and its maps pass A
    through, so its content, observation, and inherited instrument are all A. Per-emission mean
    credit pairs the goal with the weight cotangent e A, where e is the linear experiment; the
    draw changes that pullback, so its mean is positive and a constant offset moves the update.
    The goal moment map's targets pair the goal with e alone, whose mean is near zero, so the
    offset barely moves them, with no baseline needed.
    """
    emitter = Emitter.create(
        observation_map=_with_affine(_baseline_projection(1, streams), 1.0, 0.0),
        instrument_map=_with_affine(_baseline_projection(1, streams), 1.0, 0.0),
        credit=_credit(1, streams),
        controllable=False,
    )
    draws = jr.normal(jr.key(3), (4096,))
    emissions = _echo_emissions(emitter, draws)
    experiment = emissions.retained.linear_experiment[:, 0]
    weight_cotangent = experiment * draws  # The weight's derivative is the content, A.
    goals = 0.5 * draws

    def means(offset: float) -> tuple[JaxRealArray, JaxRealArray]:
        """Return the mean per-emission weight credit and the mean moment target."""
        residuals = _credit_outputs(emitter.credit, emissions, goals + offset)
        residual = residuals.baseline_goal_residual
        return jnp.mean(residual * weight_cotangent), jnp.mean(residual * experiment)

    per_emission, moment_target = means(0.0)
    offset_per_emission, offset_moment_target = means(5.0)
    per_emission_shift = offset_per_emission - per_emission
    moment_shift = offset_moment_target - moment_target
    scale = jnp.mean(weight_cotangent)
    assert scale > _NONZERO_MEAN * jnp.mean(jnp.square(experiment)) ** 0.5
    assert jnp.allclose(per_emission_shift, 5.0 * scale)
    # The offset's share of the moment target is the sample mean of e, a few percent of e A's.
    assert jnp.abs(moment_shift) < 0.1 * jnp.abs(per_emission_shift)
