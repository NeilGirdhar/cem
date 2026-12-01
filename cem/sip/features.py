"""Compose SIP circuits into sensation, intention, recruiter, prospect, and reward features.

See `features` and `sip-td-error-circuit` in the thesis.
"""

from collections.abc import Mapping
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from efax import NormalNP
from tjax import JaxRealArray, KeyArray, RngStream

from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import Credit
from cem.sip.emitter import Emitter, EmitterEmission
from cem.sip.instrument import inherit_instrument, instrument_loss
from cem.sip.losses import SIPLossOutputs
from cem.sip.messages import InstrumentedMessage
from cem.sip.mismatch import Mismatch
from cem.sip.settings import MismatchSettings, TDSettings
from cem.sip.td_error import TDError


class SIPFeatureSizes(eqx.Module):
    """Input widths for an identification feature's observation content, predictor, and gain."""

    observation_content: int
    predictor: int
    gain: int


class SIPFeatureOutputs(SIPLossOutputs):
    """An instrumented observation, its demand for explanation, and its training signals."""

    message: InstrumentedMessage  # post-gain, noised
    observation_mismatch: NormalNP  # 2n unit-presence demand signal
    reconstruction_loss: JaxRealArray  # scalar
    confounding_objective: JaxRealArray  # scalar


class SIPFeature(eqx.Module):
    """Emit an instrumented observation and learn to predict it from parent features.

    See `features` in the thesis.
    """

    emitter: Emitter
    mismatch: Mismatch
    last_message_index: eqx.nn.StateIndex[InstrumentedMessage]

    @classmethod
    def create(
        cls,
        n: int,
        sizes: SIPFeatureSizes,
        *,
        controllable: bool,
        mismatch_settings: MismatchSettings,
        streams: Mapping[str, RngStream],
    ) -> Self:
        """Build an identification feature with separate widths for its three parent inputs.

        Observation content supplies the emitted observation. The predictor supplies the causal
        prediction, the instrument, and the substrate that the credit baselines read. The gain
        width controls whether the witnesses also receive a gain instrument.
        """
        observation_map = GaussianNeuralProjection.create(
            in_features=sizes.observation_content, out_features=n, streams=streams
        )
        instrument_map = GaussianNeuralProjection.create(
            in_features=sizes.predictor, out_features=n, streams=streams
        )
        emitter = Emitter.create(
            observation_map=observation_map,
            instrument_map=instrument_map,
            desired_variance_map=GaussianNeuralProjection.create(
                in_features=sizes.predictor, out_features=n, streams=streams
            ),
            credit=_credit(sizes.predictor, n, streams),
            controllable=controllable,
        )
        mismatch_circuit = Mismatch.create(
            n,
            predictor_features=sizes.predictor,
            gain_features=sizes.gain,
            mismatch_settings=mismatch_settings,
            streams=streams,
        )
        return cls(
            emitter=emitter,
            mismatch=mismatch_circuit,
            last_message_index=eqx.nn.StateIndex(InstrumentedMessage.initial(n)),
        )

    def _step(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain: InstrumentedMessage | None,
        goal: JaxRealArray,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPFeatureOutputs]:
        """Emit an instrumented observation and score the predictor against it.

        Score the raw observation with its added local variance and save the emitted message
        in state. With no gain parent, the feature must have been built with zero gain
        features so the witnesses accept predictor instruments alone.
        """
        gain_observation = None if gain is None else gain.observation
        new_state, emitter_outputs = self.emitter.step(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain_observation=gain_observation,
            goal=goal,
        )
        mismatch_outputs = self.mismatch.step(
            raw_observation=emitter_outputs.raw_observation,
            local_variance=emitter_outputs.local_variance,
            predictor=predictor,
            gain=gain,
            streams=streams,
            inference=inference,
        )
        new_state = new_state.set(self.last_message_index, emitter_outputs.message)
        return new_state, SIPFeatureOutputs(
            message=emitter_outputs.message,
            observation_mismatch=mismatch_outputs.mismatch,
            reconstruction_loss=mismatch_outputs.reconstruction_loss,
            confounding_objective=mismatch_outputs.confounding_objective,
            loss=emitter_outputs.loss + mismatch_outputs.loss,
        )


class SensationFeature(SIPFeature):
    """Learn a sensation from the dissonance that its sensation stack supplies."""

    def step(  # ruff: ignore[too-many-arguments]
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain: InstrumentedMessage | None,
        reconstruction: JaxRealArray,
        confounding: JaxRealArray,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPFeatureOutputs]:
        """Advance the sensation one time step.

        Credit raises the emitter's goal, so the goal is the negated dissonance: the sum of the
        supplied reconstruction loss and confounding objective, negated.
        """
        return self._step(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain=gain,
            goal=-(reconstruction + confounding),
            streams=streams,
            inference=inference,
        )


class IntentionFeature(SIPFeature):
    """Learn an intention from reward, curiosity, and tracking advantages."""

    def step(  # ruff: ignore[too-many-arguments]
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain: InstrumentedMessage | None,
        reward: JaxRealArray,
        curiosity: JaxRealArray,
        tracking: JaxRealArray,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPFeatureOutputs]:
        return self._step(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain=gain,
            goal=reward + curiosity + tracking,
            streams=streams,
            inference=inference,
        )


class SensationInputFeature(eqx.Module):
    """Use the supplied observation as the prediction target at the base of the sensation stack."""

    instrument_map: GaussianNeuralProjection
    mismatch: Mismatch
    last_message_index: eqx.nn.StateIndex[InstrumentedMessage]

    @classmethod
    def create(
        cls,
        n: int,
        *,
        predictor_features: int,
        gain_features: int = 0,
        mismatch_settings: MismatchSettings,
        streams: Mapping[str, RngStream],
    ) -> Self:
        return cls(
            instrument_map=GaussianNeuralProjection.create(
                in_features=predictor_features, out_features=n, streams=streams
            ),
            mismatch=Mismatch.create(
                n,
                predictor_features=predictor_features,
                gain_features=gain_features,
                mismatch_settings=mismatch_settings,
                streams=streams,
            ),
            last_message_index=eqx.nn.StateIndex(InstrumentedMessage.initial(n)),
        )

    def step(
        self,
        state: eqx.nn.State,
        *,
        observation: NormalNP,
        predictor: InstrumentedMessage,
        gain: InstrumentedMessage | None,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPFeatureOutputs]:
        """Pair the supplied observation with an inherited instrument and score its prediction.

        The supplied observation is already the target, so there is no learned observation map
        or local noise. The instrument loss fits the inherited instrument to the supplied
        observation. Save the outgoing message after any gain scaling.
        """
        inherited_instrument = inherit_instrument(self.instrument_map, predictor.instrument)
        local_variance = jnp.zeros_like(inherited_instrument.mean())

        gain_mean = None if gain is None else gain.observation.mean()
        if gain_mean is None:
            out_observation = observation
            out_instrument = inherited_instrument
        else:
            # See `evidence-scaling-link` in the thesis.
            out_observation = observation.scale_evidence(gain_mean)
            out_instrument = inherited_instrument.scale_evidence(gain_mean)

        mismatch_outputs = self.mismatch.step(
            raw_observation=observation,
            local_variance=local_variance,
            predictor=predictor,
            gain=gain,
            streams=streams,
            inference=inference,
        )
        message = InstrumentedMessage(observation=out_observation, instrument=out_instrument)
        state = state.set(self.last_message_index, message)
        return state, SIPFeatureOutputs(
            message=message,
            observation_mismatch=mismatch_outputs.mismatch,
            reconstruction_loss=mismatch_outputs.reconstruction_loss,
            confounding_objective=mismatch_outputs.confounding_objective,
            loss=mismatch_outputs.loss
            + instrument_loss(inherited_instrument, observation, gain_mean),
        )


class RecruiterFeature(eqx.Module):
    """Emit the gain that determines how strongly other features participate."""

    feature: SensationFeature

    @classmethod
    def create(
        cls,
        n: int,
        *,
        observation_content_features: int,
        predictor_features: int,
        mismatch_settings: MismatchSettings,
        streams: Mapping[str, RngStream],
    ) -> Self:
        sizes = SIPFeatureSizes(
            observation_content=observation_content_features,
            predictor=predictor_features,
            gain=0,
        )
        return cls(
            feature=SensationFeature.create(
                n,
                sizes,
                controllable=True,
                mismatch_settings=mismatch_settings,
                streams=streams,
            )
        )

    def step(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        reconstruction: JaxRealArray,
        confounding: JaxRealArray,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPFeatureOutputs]:
        """Advance the recruiter one time step, with no gain parent.

        Negating the confounding objective turns the sensation's negated dissonance into negated
        disutility: the confounding objective minus the reconstruction loss.
        """
        return self.feature.step(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain=None,
            reconstruction=reconstruction,
            confounding=-confounding,
            streams=streams,
            inference=inference,
        )


class ProspectFeatureOutputs(SIPLossOutputs):
    """An instrumented reward predictor and the losses that train it."""

    message: InstrumentedMessage


class ProspectFeature(eqx.Module):
    """Supply an instrumented predictor that helps the critic learn what causes reward."""

    emitter: Emitter
    last_message_index: eqx.nn.StateIndex[InstrumentedMessage]

    @classmethod
    def create(
        cls,
        n: int,
        *,
        observation_content_features: int,
        predictor_features: int,
        streams: Mapping[str, RngStream],
    ) -> Self:
        observation_map = GaussianNeuralProjection.create(
            in_features=observation_content_features, out_features=n, streams=streams
        )
        instrument_map = GaussianNeuralProjection.create(
            in_features=predictor_features, out_features=n, streams=streams
        )
        emitter = Emitter.create(
            observation_map=observation_map,
            instrument_map=instrument_map,
            desired_variance_map=GaussianNeuralProjection.create(
                in_features=predictor_features, out_features=n, streams=streams
            ),
            credit=_credit(predictor_features, n, streams),
            controllable=False,
        )
        return cls(
            emitter=emitter,
            last_message_index=eqx.nn.StateIndex(InstrumentedMessage.initial(n)),
        )

    def emit(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation_content: NormalNP,
        predictor: InstrumentedMessage,
        gain: InstrumentedMessage | None,
    ) -> tuple[eqx.nn.State, EmitterEmission]:
        """Emit the prospect's message, before the TD feature scores the critic.

        Passes `gain.observation` to the emitter for evidence scaling when a gain parent is wired
        in; the instrument half is unused because there is no mismatch circuit. `gain=None` skips
        evidence scaling.
        """
        gain_observation = None if gain is None else gain.observation
        new_state, emission = self.emitter.emit(
            state,
            key,
            observation_content=observation_content,
            predictor=predictor,
            gain_observation=gain_observation,
        )
        new_state = new_state.set(self.last_message_index, emission.message)
        return new_state, emission

    def credit(
        self,
        state: eqx.nn.State,
        emission: EmitterEmission,
        *,
        reconstruction: JaxRealArray,
        confounding: JaxRealArray,
    ) -> tuple[eqx.nn.State, ProspectFeatureOutputs]:
        """Credit the TD feature's dissonance from this step, after it has scored the critic.

        The reconstruction loss and confounding objective score the delayed prediction, which the
        prospects emitted at the previous step, so the lag filter's goal arrives one step after its
        emission. Credit raises the
        emitter's goal, so the goal is the negated dissonance of the TD prediction: the sum of its
        reconstruction loss and confounding objective, negated.
        """
        new_state, _, credit_loss = self.emitter.credit_goal(
            state, emission, -(reconstruction + confounding)
        )
        return new_state, ProspectFeatureOutputs(
            message=emission.message, loss=emission.loss + credit_loss
        )


class TDFeatureOutputs(SIPLossOutputs):
    """The observed reward, the advantage signal, and the dissonance of predicting reward."""

    observation: NormalNP  # the supplied reward observation, passed through unchanged
    advantage: JaxRealArray  # TD error in reward, replaces observation mismatch
    reconstruction_loss: JaxRealArray  # scalar
    confounding_objective: JaxRealArray  # scalar
    uncertainty_loss: JaxRealArray  # scalar


class TDFeature(eqx.Module):
    """Learn the value of observed reward and supply credit signals that guide the agent."""

    td_error: TDError
    last_advantage_index: eqx.nn.StateIndex[JaxRealArray]

    @classmethod
    def create(
        cls,
        n: int,
        *,
        predictor_features: int,
        td_settings: TDSettings,
        streams: Mapping[str, RngStream],
    ) -> Self:
        return cls(
            td_error=TDError.create(
                n,
                predictor_features=predictor_features,
                td_settings=td_settings,
                streams=streams,
            ),
            last_advantage_index=eqx.nn.StateIndex(jnp.zeros(n, dtype=jnp.float64)),
        )

    def step(
        self,
        state: eqx.nn.State,
        *,
        reward_observation: NormalNP,
        predictor: InstrumentedMessage,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, TDFeatureOutputs]:
        """Score the reward prediction and retain the advantage for the next intention update.

        The advantage is the difference between the bootstrap target mean and the delayed
        prediction mean. The prediction's dissonance goes to the prospects within this step.
        """
        new_state, td_outputs = self.td_error.step(
            state,
            reward_observation=reward_observation,
            predictor=predictor,
            streams=streams,
            inference=inference,
        )
        new_state = new_state.set(self.last_advantage_index, td_outputs.advantage)
        return new_state, TDFeatureOutputs(
            observation=reward_observation,
            advantage=td_outputs.advantage,
            reconstruction_loss=td_outputs.reconstruction_loss,
            confounding_objective=td_outputs.confounding_objective,
            uncertainty_loss=td_outputs.uncertainty_loss,
            loss=td_outputs.loss,
        )


def _credit(substrate_features: int, channels: int, streams: Mapping[str, RngStream]) -> Credit:
    """Build a credit circuit whose maps read a substrate of the given width.

    The goal baseline map emits one component, and the goal moment map emits a linear moment, a
    quadratic moment, and an expected total variance per channel.
    """

    def substrate_map(out_features: int) -> GaussianNeuralProjection:
        return GaussianNeuralProjection.create(
            in_features=substrate_features, out_features=out_features, streams=streams
        )

    return Credit.create(substrate_map(1), substrate_map(3 * channels))
