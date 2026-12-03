"""SIP emitter circuit: observation map, instrument map, noise top-up, gain."""

from collections.abc import Mapping
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from efax import NormalNP, NormalPP
from jax.lax import stop_gradient
from tjax import JaxRealArray, KeyArray, RngStream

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
    """The outgoing message and the training data and losses available at emission.

    `variation_loss` sums the instrument loss and the desired variance loss, which fit the
    inherited instrument and the desired variance. The loss holds every term that needs no goal:
    the variation loss, the observation credit at unit scale, and the total variance loss.
    """

    message: InstrumentedMessage
    raw_observation: NormalNP
    noised_instrument: NormalNP
    local_variance: JaxRealArray
    variation_loss: JaxRealArray  # scalar
    credit_emission: CreditEmission


class EmitterOutputs(SIPLossOutputs):
    """An emission and the fit of the credit maps to the goal that arrives with it."""

    emission: EmitterEmission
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
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain_observation: NormalNP | None,
    ) -> EmitterEmission:
        """Emit an instrumented observation and apply its credit.

        For a controllable emitter, add the same random displacement to the observation and
        its instrument. The fresh noise fills the positive gap between the desired variance and
        the squared inherited instrument mean. The desired variance map reads the parents'
        instruments, so the noise scale stays exogenous, and estimates the raw observation's
        variance, which sets the desired experiment size.

        Apply gain to the precision of both outgoing messages. With no gain observation, emit
        both at their original precision and use unit gain for credit.

        Moment, precision, and shrinkage credit come from the goal moment map's predictions and
        this emission's own signals, so none waits for the goal. Sum their signal cotangents on the
        raw mean and precision, pull the sum back through the observation map as it ran, and apply
        it now, at unit scale. The instrument map reads the predictor's instrument, and credit
        retains the substrate formed from the predictor's paired observation and instrument, which
        the goal that arrives next fits the goal moment map to.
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
            gain=gain,
            noised_instrument=noised_instrument,
            predictor=predictor,
            raw_observation=raw_observation,
        )
        observation_cotangent = self.observation_projection.drift(
            pullback,
            ObservationCoordinates(
                mean=credit_emission.moment_contribution + credit_emission.shrinkage_cotangent,
                precision=(
                    credit_emission.precision_contribution
                    + credit_emission.precision_shrinkage_cotangent
                ),
            ),
        )
        observation_loss = self.observation_projection.get_loss(
            observation_cotangent, jnp.asarray(1.0)
        )
        variation_loss = instrument_loss(
            inherited_instrument, raw_observation, gain
        ) + desired_variance_loss(log_desired_variance, raw_observation, gain)
        return EmitterEmission(
            message=InstrumentedMessage(observation, instrument),
            raw_observation=raw_observation,
            noised_instrument=noised_instrument,
            local_variance=local_variance,
            variation_loss=variation_loss,
            credit_emission=credit_emission,
            loss=variation_loss + observation_loss + credit_emission.total_variance_loss,
        )

    def credit_goal(
        self, state: eqx.nn.State, emission: EmitterEmission, goal: JaxRealArray
    ) -> tuple[eqx.nn.State, CreditOutputs]:
        """Fit the goal baseline and goal moments to the retained emission, then retain this one.

        The arriving goal reaches the observation map only through the goal moment map, which
        shapes the credit of later emissions.
        """
        return self.credit.credit(state, emission.credit_emission, goal)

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

        A feature whose goal is computed later in the step from its own emission cannot use this.
        Prospects are the example: the TD feature computes their goal from the messages they emit,
        so `RewardCritic.step` calls `emit` on each prospect, runs the TD feature, and then calls
        `credit_goal`. See `emit`, `credit_goal`, and `Credit`.
        """
        emission = self.emit(
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain_observation=gain_observation,
        )
        state, credit_outputs = self.credit_goal(state, emission, goal)
        return state, EmitterOutputs(
            emission=emission,
            credit_outputs=credit_outputs,
            loss=emission.loss + credit_outputs.loss,
        )

    @classmethod
    def create(
        cls,
        n: int,
        *,
        observation_content_features: int,
        predictor_features: int,
        controllable: bool,
        streams: Mapping[str, RngStream],
    ) -> Self:
        """Build an emitter for `n` channels.

        The observation map reads the observation content. The instrument and desired variance maps
        read the predictor's instruments, and the credit maps read its substrate, which has the
        predictor's width. See `from_maps` and `Credit.create`.
        """

        def projection(in_features: int) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=in_features, out_features=n, streams=streams
            )

        observation_map = projection(observation_content_features)
        instrument_map = projection(predictor_features)
        desired_variance_map = projection(predictor_features)
        return cls.from_maps(
            observation_map,
            instrument_map,
            Credit.create(n, substrate_features=predictor_features, streams=streams),
            desired_variance_map=desired_variance_map,
            controllable=controllable,
        )

    @classmethod
    def from_maps(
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
