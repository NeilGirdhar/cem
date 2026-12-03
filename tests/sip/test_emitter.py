from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from efax import NormalNP
from jax import tree
from tjax import KeyArray, RngStream

from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import Credit
from cem.sip.emitter import Emitter, EmitterOutputs
from cem.sip.messages import InstrumentedMessage

from .tools import _clone, _message


def _emitter(
    n: int,
    *,
    content_dim: int,
    instrument_dim: int,
    controllable: bool,
    streams: Mapping[str, RngStream],
) -> Emitter:
    observation_map = GaussianNeuralProjection.create(
        in_features=content_dim, out_features=n, hidden_features=(), streams=streams
    )
    instrument_map = GaussianNeuralProjection.create(
        in_features=instrument_dim, out_features=n, hidden_features=(), streams=streams
    )

    def substrate_map(out_features: int) -> GaussianNeuralProjection:
        return GaussianNeuralProjection.create(
            in_features=instrument_dim,
            out_features=out_features,
            hidden_features=(),
            streams=streams,
        )

    credit = Credit.create(substrate_map(1), substrate_map(3 * n))
    return Emitter.create(
        observation_map=observation_map,
        instrument_map=instrument_map,
        desired_variance_map=substrate_map(n),
        credit=credit,
        controllable=controllable,
    )


def _paired(instrument: NormalNP) -> InstrumentedMessage:
    """Pair a predictor instrument with a unit-precision predictor observation."""
    size = instrument.shape[0]
    return InstrumentedMessage(_message(jnp.full(size, 0.3), jnp.ones(size)), instrument)


def _inherited(emitter: Emitter, predictor_instrument: NormalNP) -> tuple[jnp.ndarray, jnp.ndarray]:
    inherited = emitter.instrument_map.infer(predictor_instrument).to_precision_parametrization()
    return inherited.mean, inherited.precision


def test_local_variance_tops_up_to_the_desired_variance(
    streams: Mapping[str, RngStream],
) -> None:
    """V_local is max(0, V_desired - mean_inh^2); V_desired reads the parents' instruments."""
    n = 3
    emitter = _emitter(n, content_dim=1, instrument_dim=4, controllable=True, streams=streams)
    predictor_instrument = _message(
        jnp.asarray([0.4, -0.3, 0.1, 0.2]), jnp.asarray([1.0, 2.0, 0.5, 1.0])
    )
    inherited_mean, inherited_precision = _inherited(emitter, predictor_instrument)
    del inherited_precision
    desired = jnp.exp(emitter.desired_variance_map.infer(predictor_instrument).mean())
    expected = jnp.maximum(0.0, desired - jnp.square(inherited_mean))
    state = eqx.nn.State(emitter)
    _, outputs = emitter.step(
        state,
        jr.key(0),
        observation_content=_message(jnp.asarray([0.3]), jnp.ones(1)),
        predictor=_paired(predictor_instrument),
        gain_observation=_message(jnp.ones(n), jnp.ones(n)),
        goal=jnp.asarray(0.0),
    )
    assert jnp.allclose(outputs.local_variance, expected)


def test_same_displacement_shifts_both_means(streams: Mapping[str, RngStream]) -> None:
    """One fresh displacement shifts the raw observation and inherited instrument alike.

    `(noised_inst.mean - inherited.mean)` and `(raw.mean - obs_map(content).mean)`
    must be equal. The `raw_observation` the emitter returns is pre-noise.
    """
    n = 2
    emitter = _emitter(n, content_dim=1, instrument_dim=n, controllable=True, streams=streams)
    state = eqx.nn.State(emitter)
    predictor_instrument = _message(jnp.asarray([1.0, -1.0]), jnp.asarray([0.5, 0.25]))
    inherited_mean, _ = _inherited(emitter, predictor_instrument)
    _, outputs = emitter.step(
        state,
        jr.key(7),
        observation_content=_message(jnp.asarray([0.3]), jnp.ones(1)),
        predictor=_paired(predictor_instrument),
        gain_observation=_message(jnp.ones(n), jnp.ones(n)),
        goal=jnp.asarray(0.0),
    )
    noised_inst_mean = outputs.noised_instrument.mean()
    inst_displacement = noised_inst_mean - inherited_mean
    # `observation` is gain-scaled with gain=1 here, so its mean equals the noised
    # raw mean; `raw_observation.mean` is pre-noise.
    raw_mean = outputs.raw_observation.mean()
    obs_mean = outputs.message.observation.mean()
    obs_displacement = obs_mean - raw_mean
    assert jnp.allclose(inst_displacement, obs_displacement)


def test_non_controllable_passes_through(streams: Mapping[str, RngStream]) -> None:
    """Without noise, `observation` equals `raw_observation.scale_evidence(gain)`."""
    n = 2
    emitter = _emitter(n, content_dim=1, instrument_dim=n, controllable=False, streams=streams)
    state = eqx.nn.State(emitter)
    gain = jnp.asarray([2.0, 0.5])
    _, outputs = emitter.step(
        state,
        jr.key(0),
        observation_content=_message(jnp.asarray([0.4]), jnp.ones(1)),
        predictor=_paired(_message(jnp.asarray([0.1, 0.2]), jnp.asarray([1.0, 1.0]))),
        gain_observation=_message(gain, jnp.ones(n)),
        goal=jnp.asarray(0.0),
    )
    assert jnp.allclose(outputs.local_variance, 0.0)
    assert jnp.allclose(
        outputs.message.observation.mean_times_precision,
        gain * outputs.raw_observation.mean_times_precision,
    )
    assert jnp.allclose(
        outputs.message.observation.negative_half_precision,
        gain * outputs.raw_observation.negative_half_precision,
    )


def test_credit_applies_at_emission(streams: Mapping[str, RngStream]) -> None:
    """Each emission's credit reaches the observation map at once, and the goal the moment map.

    The mean, precision, and shrinkage drifts apply at unit scale on the step they are emitted, so
    the observation map's gradient is minus their sum and does not depend on the goal. The goal
    that follows an emission trains the goal baseline and goal moment map, which shape later
    credit.
    """
    n = 2
    emitter = _emitter(n, content_dim=1, instrument_dim=n, controllable=False, streams=streams)
    content = _message(jnp.asarray([0.5]), jnp.ones(1))
    predictor = _paired(_message(jnp.asarray([0.1, -0.2]), jnp.asarray([1.0, 1.0])))
    gain_observation = _message(jnp.ones(n), jnp.ones(n))

    def step(
        em: Emitter, state: eqx.nn.State, key: KeyArray, goal: float
    ) -> tuple[eqx.nn.State, EmitterOutputs]:
        return em.step(
            state,
            key,
            observation_content=content,
            predictor=predictor,
            gain_observation=gain_observation,
            goal=jnp.asarray(goal),
        )

    state, _ = step(emitter, eqx.nn.State(emitter), jr.key(0), 0.0)
    _, emission = emitter.emit(
        _clone(state),
        jr.key(1),
        observation_content=content,
        predictor=predictor,
        gain_observation=gain_observation,
    )
    credit_drift = sum(
        drift.layers[0].weight.value
        for drift in (emission.mean_drift, emission.precision_drift, emission.shrinkage_drift)
    )

    def gradients(goal: float) -> Emitter:
        def loss_fn(em: Emitter) -> jnp.ndarray:
            _, outputs = step(em, _clone(state), jr.key(1), goal)
            return outputs.loss

        return eqx.filter_grad(loss_fn)(emitter)

    low, high = gradients(0.0), gradients(1.0)
    assert jnp.any(jnp.abs(credit_drift) > 0)
    assert jnp.allclose(low.observation_map.layers[0].weight.value, -credit_drift)
    assert jnp.allclose(high.observation_map.layers[0].weight.value, -credit_drift)
    low_moment, high_moment = (g.credit.goal_moment_map.layers[0].bias.value for g in (low, high))
    assert not jnp.allclose(low_moment, high_moment)


def test_goal_does_not_credit_its_own_step(streams: Mapping[str, RngStream]) -> None:
    """With nothing retained, the goal leaves the observation map's gradient unchanged."""
    n = 2
    emitter = _emitter(n, content_dim=1, instrument_dim=n, controllable=False, streams=streams)

    def weight_gradient(goal: float) -> jnp.ndarray:
        def loss_fn(em: Emitter) -> jnp.ndarray:
            _, outputs = em.step(
                eqx.nn.State(em),
                jr.key(0),
                observation_content=_message(jnp.asarray([0.5]), jnp.ones(1)),
                predictor=_paired(_message(jnp.asarray([0.1, -0.2]), jnp.asarray([1.0, 1.0]))),
                gain_observation=_message(jnp.ones(n), jnp.ones(n)),
                goal=jnp.asarray(goal),
            )
            return outputs.loss

        grads = eqx.filter_grad(loss_fn)(emitter)
        return grads.observation_map.layers[0].weight.value

    assert jnp.allclose(weight_gradient(1.0), weight_gradient(0.0))


def test_observation_projection_stops_gradients_at_its_input(
    streams: Mapping[str, RngStream],
) -> None:
    emitter = _emitter(2, content_dim=1, instrument_dim=2, controllable=False, streams=streams)
    content = _message(jnp.asarray([0.5]), jnp.ones(1))

    def raw_mean(inputs: tuple[Emitter, NormalNP]) -> jnp.ndarray:
        model, observation_content = inputs
        observation, _ = model.observation_projection.infer(observation_content)
        mean = observation.mean()
        return jnp.sum(mean)

    emitter_gradient, content_gradient = eqx.filter_grad(raw_mean)((emitter, content))
    assert jnp.allclose(content_gradient.mean_times_precision, 0.0)
    assert jnp.allclose(content_gradient.negative_half_precision, 0.0)
    assert jnp.any(emitter_gradient.observation_map.layers[-1].bias.value != 0)


def test_instrument_loss_trains_only_the_instrument_map(
    streams: Mapping[str, RngStream],
) -> None:
    """The emitter's loss trains its instrument and desired variance maps, not its inputs."""
    n = 2
    emitter = _emitter(n, content_dim=1, instrument_dim=n, controllable=True, streams=streams)
    state = eqx.nn.State(emitter)

    def loss_fn(
        em: Emitter, predictor: InstrumentedMessage, gain_observation: NormalNP
    ) -> jnp.ndarray:
        _, outputs = em.step(
            state,
            jr.key(0),
            observation_content=_message(jnp.asarray([0.5]), jnp.ones(1)),
            predictor=predictor,
            gain_observation=gain_observation,
            goal=jnp.asarray(0.0),
        )
        return outputs.loss

    model_gradient, predictor_gradient, gain_gradient = eqx.filter_grad(
        lambda args: loss_fn(*args)
    )(
        (
            emitter,
            _paired(_message(jnp.asarray([0.1, -0.2]), jnp.asarray([1.0, 2.0]))),
            _message(jnp.asarray([0.6, 0.9]), jnp.ones(n)),
        )
    )
    assert jnp.any(jnp.abs(model_gradient.instrument_map.layers[-1].weight.value) > 0)
    assert jnp.any(jnp.abs(model_gradient.desired_variance_map.layers[-1].weight.value) > 0)
    assert all(jnp.allclose(leaf, 0.0) for leaf in tree.leaves((predictor_gradient, gain_gradient)))
