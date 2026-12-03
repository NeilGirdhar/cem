"""SIP emitter circuit: observation map, instrument map, noise top-up, gain."""

from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from efax import NormalNP, NormalPP
from jax.lax import stop_gradient
from tjax import JaxRealArray, KeyArray

from cem.framework.graph import CotangentTraining
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import Credit, CreditEmission, CreditOutputs
from cem.sip.instrument import desired_variance_loss, inherit_instrument, instrument_loss
from cem.sip.losses import SIPLossOutputs
from cem.sip.messages import InstrumentedMessage


class ObservationCoordinates(eqx.Module):
    """Represent raw Gaussian means and precisions, with one entry per channel.

    The observation pullback accepts cotangents in the same coordinates. To assign
    credit to one coordinate, supply zeros for the other.
    """

    mean: JaxRealArray
    precision: JaxRealArray


type _ObservationProjection = CotangentTraining[
    GaussianNeuralProjection, NormalNP, ObservationCoordinates, NormalNP
]


class EmitterEmission(SIPLossOutputs):
    """The outgoing message, the signals used to score it, and its credit.

    The drifts are the parameter cotangents that moment, precision, and shrinkage credit pull back
    to. `variation_loss` sums the instrument loss and the desired variance loss. The loss holds
    every term that needs no goal: the variation loss, the three credit terms at unit scale, and
    the total variance loss.
    """

    message: InstrumentedMessage
    raw_observation: NormalNP
    noised_instrument: NormalNP
    local_variance: JaxRealArray
    mean_drift: GaussianNeuralProjection
    precision_drift: GaussianNeuralProjection
    shrinkage_drift: GaussianNeuralProjection
    variation_loss: JaxRealArray  # scalar
    credit_emission: CreditEmission


class EmitterOutputs(SIPLossOutputs):
    """The outgoing message and the signals used to score and train its observation."""

    message: InstrumentedMessage
    raw_observation: NormalNP
    noised_instrument: NormalNP
    local_variance: JaxRealArray
    credit_emission: CreditEmission
    credit_outputs: CreditOutputs


class Emitter(eqx.Module):
    """Emit a feature's observation with an instrument that tracks its experimental variation.

    See `sip-emitter` in the thesis.
    """

    observation_projection: _ObservationProjection
    instrument_map: GaussianNeuralProjection
    desired_variance_map: GaussianNeuralProjection
    credit: Credit
    controllable: bool = eqx.field(static=True)

    @property
    def observation_map(self) -> GaussianNeuralProjection:
        return self.observation_projection.model

    def emit(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain_observation: NormalNP | None,
    ) -> tuple[eqx.nn.State, EmitterEmission]:
        """Emit an instrumented observation and apply its credit.

        For a controllable emitter, add the same random displacement to the observation and
        its instrument. The fresh noise fills the positive gap between the desired variance and
        the squared inherited instrument mean. The desired variance map reads the parents'
        instruments, so the noise scale stays exogenous, and estimates the raw observation's
        variance, which sets the desired experiment size.

        Apply gain to the precision of both outgoing messages. With no gain observation, emit
        both at their original precision and use unit gain for credit.

        Moment, precision, and shrinkage credit come from the goal moment map's predictions and
        this emission's own signals, so none waits for the goal. Each is pulled back through the
        map as it ran and applied now, at unit scale. The instrument map reads the predictor's
        instrument, and credit retains the substrate formed from the predictor's paired observation
        and instrument, which the goal that arrives next fits the goal moment map to.
        """
        raw_observation, pullback = self.observation_projection.infer(observation_content)
        inherited_instrument = inherit_instrument(self.instrument_map, predictor.instrument)
        inherited = inherited_instrument.to_variance_parametrization()
        log_desired_variance = self.desired_variance_map.infer(
            jax.lax.stop_gradient(predictor.instrument)
        ).mean()

        if self.controllable:
            desired_variance = jnp.exp(log_desired_variance)
            local_variance = jnp.maximum(0.0, desired_variance - jnp.square(inherited.mean))
            displacement = jnp.sqrt(local_variance) * jr.normal(key, inherited.mean.shape)
            noised_raw_observation = _shift_mean(raw_observation, displacement)
            noised_instrument = _shift_mean(inherited_instrument, displacement)
        else:
            local_variance = jnp.zeros_like(inherited.mean)
            noised_raw_observation = raw_observation
            noised_instrument = inherited_instrument

        gain = None if gain_observation is None else gain_observation.mean()
        if gain is None:
            observation = noised_raw_observation
            instrument = noised_instrument
        else:
            # See `evidence-scaling-link` in the thesis.
            observation = noised_raw_observation.scale_evidence(gain)
            instrument = noised_instrument.scale_evidence(gain)

        credit_emission = self.credit.emit(
            gain_observation=gain_observation,
            noised_instrument=noised_instrument,
            predictor=predictor,
            raw_observation=raw_observation,
        )
        moment_contribution = credit_emission.moment_contribution
        precision_contribution = credit_emission.precision_contribution
        mean_drift = self.observation_projection.drift(
            pullback,
            ObservationCoordinates(
                mean=moment_contribution, precision=jnp.zeros_like(precision_contribution)
            ),
        )
        precision_drift = self.observation_projection.drift(
            pullback,
            ObservationCoordinates(
                mean=jnp.zeros_like(moment_contribution), precision=precision_contribution
            ),
        )
        shrinkage_drift = self.observation_projection.drift(
            pullback,
            ObservationCoordinates(
                mean=credit_emission.shrinkage_cotangent,
                precision=credit_emission.precision_shrinkage_cotangent,
            ),
        )
        variation_loss = instrument_loss(
            inherited_instrument, raw_observation, gain
        ) + desired_variance_loss(log_desired_variance, raw_observation, gain)
        unit = jnp.asarray(1.0)
        credit_loss = (
            self.observation_projection.get_loss(mean_drift, unit)
            + self.observation_projection.get_loss(precision_drift, unit)
            + self.observation_projection.get_loss(shrinkage_drift, unit)
        )
        return state, EmitterEmission(
            message=InstrumentedMessage(observation, instrument),
            raw_observation=raw_observation,
            noised_instrument=noised_instrument,
            local_variance=local_variance,
            mean_drift=mean_drift,
            precision_drift=precision_drift,
            shrinkage_drift=shrinkage_drift,
            variation_loss=variation_loss,
            credit_emission=credit_emission,
            loss=variation_loss + credit_loss + credit_emission.total_variance_loss,
        )

    def credit_goal(
        self, state: eqx.nn.State, emission: EmitterEmission, goal: JaxRealArray
    ) -> tuple[eqx.nn.State, CreditOutputs, JaxRealArray]:
        """Fit the goal baseline and goal moments to the retained emission, then retain this one.

        The arriving goal reaches the observation map only through the goal moment map, which
        shapes the credit of later emissions. Return the new state, the credit outputs, and the
        loss, the sum of the goal baseline and goal moment losses.
        """
        new_state, credit_outputs = self.credit.credit(state, emission.credit_emission, goal)
        loss = credit_outputs.goal_baseline_loss + credit_outputs.goal_moment_loss
        return new_state, credit_outputs, loss

    def step(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain_observation: NormalNP | None,
        goal: JaxRealArray,
    ) -> tuple[eqx.nn.State, EmitterOutputs]:
        """Emit, then fit the credit maps to a goal that is already available at this step.

        See `emit` and `credit_goal`.
        """
        state, emission = self.emit(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain_observation=gain_observation,
        )
        state, credit_outputs, credit_loss = self.credit_goal(state, emission, goal)
        return state, EmitterOutputs(
            message=emission.message,
            raw_observation=emission.raw_observation,
            noised_instrument=emission.noised_instrument,
            local_variance=emission.local_variance,
            credit_emission=emission.credit_emission,
            credit_outputs=credit_outputs,
            loss=emission.loss + credit_loss,
        )

    @classmethod
    def create(
        cls,
        observation_map: GaussianNeuralProjection,
        instrument_map: GaussianNeuralProjection,
        credit: Credit,
        *,
        desired_variance_map: GaussianNeuralProjection,
        controllable: bool,
    ) -> Self:
        observation_projection: _ObservationProjection = CotangentTraining(
            observation_map, _project_observation
        )
        return cls(
            observation_projection=observation_projection,
            instrument_map=instrument_map,
            desired_variance_map=desired_variance_map,
            credit=credit,
            controllable=controllable,
        )


def _project_observation(
    model: GaussianNeuralProjection, content: NormalNP
) -> tuple[ObservationCoordinates, NormalNP]:
    """Project the content while confining observation credit to the map parameters."""
    observation = model.infer(stop_gradient(content))
    moments = observation.to_precision_parametrization()
    return ObservationCoordinates(mean=moments.mean, precision=moments.precision), observation


def _shift_mean(message: NormalNP, displacement: JaxRealArray) -> NormalNP:
    """Shift a Gaussian message's mean by `displacement`, preserving precision."""
    moments = message.to_precision_parametrization()
    return NormalPP(moments.mean + displacement, moments.precision).to_nat()
