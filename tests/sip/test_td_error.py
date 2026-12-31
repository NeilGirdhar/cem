from collections.abc import Mapping
from dataclasses import replace
from typing import TypedDict

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from efax import NormalNP, NormalPP, NormalVP
from jax import tree
from tjax import JaxRealArray, RngStream

from cem.sip import InstrumentedMessage
from cem.sip.settings import TDSettings
from cem.sip.td_error import TDError

from .tools import _i_message, _message


class _StepInputs(TypedDict):
    reward_observation: NormalNP
    predictor: InstrumentedMessage


def _td_error(n: int, streams: Mapping[str, RngStream], *, discount: float = 1.0) -> TDError:
    return TDError.create(
        n,
        predictor_features=2,
        discount=discount,
        td_settings=TDSettings(),
        causal_gain=1.0,
        streams=streams,
    )


def _inputs(n: int) -> _StepInputs:
    return _StepInputs(
        reward_observation=_message(jnp.ones(n), jnp.ones(n)),
        predictor=_i_message(
            NormalPP(jnp.asarray([0.3, -0.2]), jnp.ones(2)),
            NormalPP(jnp.asarray([0.5, 0.1]), jnp.ones(2)),
        ),
    )


def test_advantage_equals_bootstrap_minus_delayed_mean(
    streams: Mapping[str, RngStream],
) -> None:
    n = 2
    td = _td_error(n, streams)
    state = eqx.nn.State(td)
    inputs = _inputs(n)

    # Capture initial delayed inputs before stepping (Equinox invalidates state
    # after step()).
    delayed = state.get(td.last_predictor_index)
    _, outputs = td.step(**inputs, state=state, streams=streams, inference=True)

    delayed_prediction = td.prediction_map.infer(delayed.observation)
    current_prediction = td.prediction_map.infer(inputs["predictor"].observation)
    reward_mean = inputs["reward_observation"].mean()
    cur_mean = current_prediction.mean()
    del_mean = delayed_prediction.mean()

    expected_advantage = reward_mean + td.discount.value * cur_mean - del_mean
    assert jnp.allclose(outputs.advantage, expected_advantage)


def test_state_delays_predictor_inputs_by_one_step(
    streams: Mapping[str, RngStream],
) -> None:
    n = 2
    td = _td_error(n, streams)
    state = eqx.nn.State(td)
    inputs = _inputs(n)

    new_state, _ = td.step(**inputs, state=state, streams=streams, inference=True)
    stored = new_state.get(td.last_predictor_index)
    assert jnp.allclose(
        stored.observation.mean_times_precision,
        inputs["predictor"].observation.mean_times_precision,
    )
    assert jnp.allclose(
        stored.instrument.mean_times_precision,
        inputs["predictor"].instrument.mean_times_precision,
    )


def test_second_step_delayed_prediction_matches_first_step_current_prediction(
    streams: Mapping[str, RngStream],
) -> None:
    n = 2
    td = _td_error(n, streams)
    state = eqx.nn.State(td)
    first = _inputs(n)
    state, first_outputs = td.step(**first, state=state, streams=streams, inference=True)

    # Second step uses different inputs; its delayed_prediction should come from
    # the first step's predictor_observations.
    second = _StepInputs(
        reward_observation=_message(jnp.zeros(n), jnp.ones(n)),
        predictor=_i_message(
            NormalPP(jnp.asarray([-0.5, 0.4]), jnp.ones(2)),
            NormalPP(jnp.asarray([0.2, -0.3]), jnp.ones(2)),
        ),
    )
    _, second_outputs = td.step(**second, state=state, streams=streams, inference=True)

    # On step two, delayed = first step's predictors → delayed prediction equals
    # what step one computed as its current prediction (recoverable from step
    # one's advantage).
    first_current = td.prediction_map.infer(first["predictor"].observation)
    first_cur_mean = first_current.mean()
    # second advantage = reward + gamma * (second's current mean) - (first's current mean).
    second_current = td.prediction_map.infer(second["predictor"].observation)
    second_cur_mean = second_current.mean()
    reward_mean = second["reward_observation"].mean()
    expected = reward_mean + td.discount.value * second_cur_mean - first_cur_mean
    assert jnp.allclose(second_outputs.advantage, expected)
    del first_outputs


def test_reconstruction_loss_trains_prediction_map(
    streams: Mapping[str, RngStream],
) -> None:
    n = 2
    td = _td_error(n, streams)
    state = eqx.nn.State(td)
    inputs = _inputs(n)

    def loss_fn(m: TDError) -> jnp.ndarray:
        _, out = m.step(**inputs, state=state, streams=streams, inference=True)
        return out.reconstruction_loss

    grads = eqx.filter_grad(loss_fn)(td)
    assert jnp.any(jnp.abs(grads.prediction_map.layers[-1].weight.value) > 0)


def test_uncertainty_loss_trains_prediction_map(
    streams: Mapping[str, RngStream],
) -> None:
    """The uncertainty penalty applies suppressing cotangent to delayed variance."""
    n = 2
    td = _td_error(n, streams)
    state = eqx.nn.State(td)
    inputs = _inputs(n)

    def loss_fn(m: TDError) -> jnp.ndarray:
        _, out = m.step(**inputs, state=state, streams=streams, inference=True)
        return out.uncertainty_loss

    grads = eqx.filter_grad(loss_fn)(td)
    assert jnp.any(jnp.abs(grads.prediction_map.layers[-1].weight.value) > 0)


@pytest.mark.parametrize("uncertainty_weight", [0.0, 0.5])
def test_uncertainty_weight_scales_uncertainty_loss(
    streams: Mapping[str, RngStream], uncertainty_weight: float
) -> None:
    td = TDError.create(
        2,
        predictor_features=2,
        discount=1.0,
        td_settings=TDSettings(uncertainty_weight=uncertainty_weight),
        causal_gain=1.0,
        streams=streams,
    )
    state = eqx.nn.State(td)
    delayed = td.prediction_map.infer(state.get(td.last_predictor_index).observation)
    variance = delayed.to_variance_parametrization().variance
    _, out = td.step(**_inputs(2), state=state, streams=streams, inference=True)
    assert out.uncertainty_loss == pytest.approx(float(uncertainty_weight * jnp.sum(variance)))
    # The adaptive weights' meta-loss adds each weight times its channel's calibration excess.
    expected = (
        out.reconstruction_loss
        + out.uncertainty_loss
        + uncertainty_weight * jnp.sum(out.calibration_excess)
        + out.variance_scale_loss
        + out.objectives.loss
    )
    assert out.loss == pytest.approx(float(expected))


def test_each_uncertainty_weight_scales_only_its_own_channels_variance(
    streams: Mapping[str, RngStream],
) -> None:
    """Weighting one channel presses on that channel's predicted variance and no other."""
    td = _td_error(2, streams)
    td = eqx.tree_at(lambda m: m.uncertainty_weight.value, td, jnp.asarray([0.0, 0.5]))
    state = eqx.nn.State(td)

    def loss_fn(m: TDError) -> JaxRealArray:
        _, out = m.step(**_inputs(2), state=state, streams=streams, inference=True)
        return out.uncertainty_loss

    grads = eqx.filter_grad(loss_fn)(td)
    unweighted, weighted = grads.prediction_map.layers[-1].bias_raw_variance.value
    assert unweighted == 0.0
    assert weighted > 0.0


_WITNESS_MAPS = ("integral_map", "proportional_map")
_WITNESS_LOSSES = ("integral_witness_objective", "proportional_witness_objective")


def _last_weight(m: TDError, name: str) -> JaxRealArray:
    return getattr(m.witnesses, name).perceptron.layers[-1].weight.value


def _output_gradients(td: TDError, name: str, streams: Mapping[str, RngStream]) -> TDError:
    """Return the gradients of one witness-related objective with respect to the circuit."""
    state = eqx.nn.State(td)

    def output(m: TDError) -> JaxRealArray:
        _, out = m.step(**_inputs(2), state=state, streams=streams, inference=True)
        return getattr(out.objectives, name)

    return eqx.filter_grad(output)(td)


@pytest.mark.parametrize("witness_map", _WITNESS_MAPS)
def test_confounding_objective_does_not_train_witness_maps(
    streams: Mapping[str, RngStream], witness_map: str
) -> None:
    td = _td_error(2, streams)
    grads = _output_gradients(td, "confounding_objective", streams)
    assert jnp.allclose(_last_weight(grads, witness_map), 0.0)


@pytest.mark.parametrize("witness_loss", _WITNESS_LOSSES)
def test_witness_objectives_do_not_train_prediction_map(
    streams: Mapping[str, RngStream], witness_loss: str
) -> None:
    td = _td_error(2, streams)
    grads = _output_gradients(td, witness_loss, streams)
    assert jnp.allclose(grads.prediction_map.layers[-1].weight.value, 0.0)


@pytest.mark.parametrize(
    ("witness_loss", "witness_map"), list(zip(_WITNESS_LOSSES, _WITNESS_MAPS, strict=True))
)
def test_each_witness_loss_trains_only_its_witness_map(
    streams: Mapping[str, RngStream], witness_loss: str, witness_map: str
) -> None:
    td = _td_error(2, streams)
    grads = _output_gradients(td, witness_loss, streams)
    (other_map,) = (name for name in _WITNESS_MAPS if name != witness_map)
    assert jnp.any(jnp.abs(_last_weight(grads, witness_map)) > 0)
    assert jnp.allclose(_last_weight(grads, other_map), 0.0)


def test_discount_scales_current_prediction_contribution_to_advantage(
    streams: Mapping[str, RngStream],
) -> None:
    """At gamma=1, advantage - (at gamma=0) equals the current prediction mean."""
    n = 2
    inputs = _inputs(n)

    td_zero = _td_error(n, streams, discount=0.0)
    state_zero = eqx.nn.State(td_zero)
    _, out_zero = td_zero.step(**inputs, state=state_zero, streams=streams, inference=True)

    td_one = eqx.tree_at(lambda m: m.discount.value, td_zero, jnp.asarray(1.0, dtype=jnp.float64))
    state_one = eqx.nn.State(td_one)
    _, out_one = td_one.step(**inputs, state=state_one, streams=streams, inference=True)

    current_prediction = td_zero.prediction_map.infer(inputs["predictor"].observation)
    cur_mean = current_prediction.mean()
    assert jnp.allclose(out_one.advantage - out_zero.advantage, cur_mean)


def test_td_error_holds_predictor_inputs_fixed(streams: Mapping[str, RngStream]) -> None:
    """No TD loss sends gradient into the current or stored predictor messages."""
    n = 2
    td = _td_error(n, streams)
    inputs = _inputs(n)
    stored = _i_message(
        NormalPP(jnp.asarray([-0.4, 0.2]), jnp.asarray([2.0, 1.0])),
        NormalPP(jnp.asarray([0.1, 0.3]), jnp.ones(2)),
    )

    def loss_fn(current: InstrumentedMessage, delayed: InstrumentedMessage) -> JaxRealArray:
        state = eqx.nn.State(td).set(td.last_predictor_index, delayed)
        _, outputs = td.step(
            state,
            reward_observation=inputs["reward_observation"],
            predictor=current,
            streams=streams,
            inference=True,
        )
        return outputs.loss

    gradients = jax.grad(loss_fn, argnums=(0, 1))(inputs["predictor"], stored)
    assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves(gradients))


def _with_variance(td: TDError, raw_variance: float) -> TDError:
    """Give every prediction the same variance by zeroing the output weights."""
    output = td.prediction_map.layers[-1]
    return eqx.tree_at(
        lambda m: (
            m.prediction_map.layers[-1].weight.value,
            m.prediction_map.layers[-1].bias_raw_variance.value,
        ),
        td,
        (
            jnp.zeros_like(output.weight.value),
            jnp.full_like(output.bias_raw_variance.value, raw_variance),
        ),
    )


def _with_silent_witnesses(td: TDError) -> TDError:
    """Zero both witnesses' outputs, so that reconstruction alone sets the calibration excess."""
    for name in _WITNESS_MAPS:
        layer = getattr(td.witnesses, name).perceptron.layers[-1]
        td = eqx.tree_at(
            lambda m, name=name: (
                getattr(m.witnesses, name).perceptron.layers[-1].weight.value,
                getattr(m.witnesses, name).perceptron.layers[-1].bias.value,
            ),
            td,
            (jnp.zeros_like(layer.weight.value), jnp.zeros_like(layer.bias.value)),
        )
    return td


@pytest.mark.parametrize(("raw_variance", "too_broad"), [(10.0, True), (-6.0, False)])
def test_adaptive_uncertainty_weight_descends_the_calibration_excess(
    streams: Mapping[str, RngStream], raw_variance: float, *, too_broad: bool
) -> None:
    """Each weight's gradient is its calibration excess, which is negative for a broad prediction.

    The meta-loss reaches only the weights, so the prediction map's gradient is unchanged.
    """
    # Discounting shrinks the inherited breadth, so the target is narrower than a broad prediction.
    base = _with_silent_witnesses(_with_variance(_td_error(2, streams, discount=0.5), raw_variance))

    def gradient(*, adaptive: bool) -> tuple[TDError, JaxRealArray]:
        td = replace(base, fixed_uncertainty_weight=not adaptive)
        state = eqx.nn.State(td)

        def loss_fn(m: TDError) -> tuple[JaxRealArray, JaxRealArray]:
            _, out = m.step(**_inputs(2), state=state, streams=streams, inference=True)
            return out.loss, out.calibration_excess

        grads, excess = eqx.filter_grad(loss_fn, has_aux=True)(td)
        return grads, excess

    adaptive_grads, excess = gradient(adaptive=True)
    fixed_grads, _ = gradient(adaptive=False)
    assert excess.shape == (2,)
    assert jnp.all((excess < 0) == too_broad)
    assert jnp.allclose(adaptive_grads.uncertainty_weight.value, excess)
    assert jnp.allclose(fixed_grads.uncertainty_weight.value, 0.0)
    assert tree.all(
        tree.map(jnp.allclose, adaptive_grads.prediction_map, fixed_grads.prediction_map)
    )


def test_uncertainty_weights_learn_from_their_own_channels(
    streams: Mapping[str, RngStream],
) -> None:
    """Where one channel is too broad and the other too narrow, their weights move oppositely."""
    td = _with_silent_witnesses(_with_variance(_td_error(2, streams, discount=0.5), 0.0))
    td = eqx.tree_at(
        lambda m: m.prediction_map.layers[-1].bias_raw_variance.value, td, jnp.asarray([10.0, -6.0])
    )
    state = eqx.nn.State(td)

    def loss_fn(m: TDError) -> JaxRealArray:
        _, out = m.step(**_inputs(2), state=state, streams=streams, inference=True)
        return out.loss

    broad, narrow = eqx.filter_grad(loss_fn)(td).uncertainty_weight.value
    assert broad < 0.0 < narrow


def test_witness_residuals_are_in_units_of_each_channels_scale(
    streams: Mapping[str, RngStream],
) -> None:
    """A channel's mean residual shrinks by its scale's root, and its variance residual by it."""
    td = _td_error(2, streams)
    td = eqx.tree_at(lambda m: m.variance_scale.value, td, jnp.log(jnp.asarray([4.0, 1.0])))
    target = NormalVP(jnp.asarray([3.0, 3.0]), jnp.asarray([2.0, 2.0]))
    prediction = NormalVP(jnp.asarray([1.0, 1.0]), jnp.asarray([2.0, 2.0]))
    residuals = td._scaled_residuals(target, prediction)  # ruff: ignore[private-member-access]
    assert jnp.allclose(residuals, jnp.asarray([[1.0, 1.0], [2.0, 4.0]]))


def test_variance_scale_descends_to_the_predicted_variance(
    streams: Mapping[str, RngStream],
) -> None:
    """The scale rises below the predicted variance and falls above it, and trains nothing else."""
    td = _with_variance(_td_error(2, streams), 3.0)
    state = eqx.nn.State(td)
    delayed = td.prediction_map.infer(state.get(td.last_predictor_index).observation)
    variance = delayed.to_variance_parametrization().variance

    def gradients(scale: JaxRealArray, *, scale_loss_only: bool) -> TDError:
        def loss_fn(m: TDError) -> JaxRealArray:
            state = eqx.nn.State(td)
            _, out = m.step(**_inputs(2), state=state, streams=streams, inference=True)
            return out.variance_scale_loss if scale_loss_only else out.loss

        return eqx.filter_grad(loss_fn)(
            eqx.tree_at(lambda m: m.variance_scale.value, td, jnp.log(scale))
        )

    either_side = gradients(variance * jnp.asarray([0.5, 2.0]), scale_loss_only=False)
    low, high = either_side.variance_scale.value
    assert low < 0.0 < high
    settled = gradients(variance, scale_loss_only=True)
    assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves(settled))


def test_calibration_excess_without_witnesses_is_the_variance_ratio(
    streams: Mapping[str, RngStream],
) -> None:
    """With silent witnesses, each excess is its channel's spread over its variance, less one."""
    td = _with_silent_witnesses(_td_error(2, streams, discount=0.5))
    state = eqx.nn.State(td)
    inputs = _inputs(2)
    delayed = td._predict(state.get(td.last_predictor_index).observation)  # ruff: ignore[private-member-access]
    current = td._predict(inputs["predictor"].observation)  # ruff: ignore[private-member-access]
    moments = td._moments(inputs["reward_observation"], current, delayed)  # ruff: ignore[private-member-access]
    _, out = td.step(**inputs, state=state, streams=streams, inference=True)
    spread = jnp.square(moments.bootstrap.mean - moments.delayed.mean) + moments.bootstrap.variance
    assert jnp.allclose(out.calibration_excess, spread / moments.delayed.variance - 1.0)
