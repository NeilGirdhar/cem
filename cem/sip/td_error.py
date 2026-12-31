"""SIP TD-error circuit: bootstrap TD reward prediction with integral and proportional witnesses."""

from collections.abc import Callable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
from efax import NormalNP, NormalVP
from tjax import JaxRealArray, RngStream

from cem.framework.graph import FixedParameter
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.losses import SIPLossOutputs
from cem.sip.messages import InstrumentedMessage, variance_from_precision
from cem.sip.parameters import (
    LogWeightParameter,
    MetaParameter,
    log_weight_parameter,
    multiplier_parameter,
)
from cem.sip.settings import TDSettings
from cem.sip.witness import Witnesses, WitnessObjectives, witness_residuals


class TDErrorOutputs(SIPLossOutputs):
    """The advantage signal and the objectives for value prediction and its witnesses."""

    advantage: JaxRealArray  # shape (n,); outgoing TD-error mean signal
    reconstruction_loss: JaxRealArray  # scalar
    uncertainty_loss: JaxRealArray  # scalar; the weighted sum of the predicted variances
    calibration_excess: JaxRealArray  # shape (n,)
    variance_scale_loss: JaxRealArray  # scalar; fits the variance scales alone
    objectives: WitnessObjectives

    @property
    def confounding_objective(self) -> JaxRealArray:
        """The confounding objective, which the delayed prediction descends."""
        return self.objectives.confounding_objective


class _Moments(eqx.Module):
    """The bootstrap target and the delayed prediction it scores."""

    bootstrap: NormalVP
    delayed: NormalVP


class TDError(eqx.Module):
    """Learn to predict return and assign credit through temporal-difference error.

    The uncertainty loss frees a broad prediction from the variance trap, where reconstruction's
    variance gradient vanishes, but it biases a calibrated prediction's variance down. Adapting the
    uncertainty weight keeps the first without the second. Each reward channel has its own weight,
    so a channel that is still too broad keeps its pressure without biasing one that has settled.
    The loss is Σ_i k_unc,i σ²_i for channel i's weight k_unc,i and predicted variance σ²_i.

    Each weight's signal is its channel's calibration excess, the natural-gradient push that the
    circuit's other losses, reconstruction and the confounding objective, exert on σ²_i:

        ρ_i = -2 σ²_i ∂(L_rec + L_conf)/∂σ²_i.

    Its conditional mean is zero at the variance those losses settle at, negative where the
    prediction is broader, and positive where it is narrower. With reconstruction alone, it is
    ((μ_boot,i - μ_i)² + σ²_boot,i) / σ²_i - 1. The weights descend the meta-loss Σ_i k_unc,i ρ_i,
    with ρ_i held fixed, so each grows while its channel's prediction is too broad and falls while
    it is too narrow. Since any positive weight makes the variance too narrow, each weight falls to
    zero once its channel's prediction settles. Measuring against reconstruction alone would let
    the weights fight purification, whose variance residual can settle the variance elsewhere.

    The witnesses read each channel's residuals in units of its variance scale, a learned estimate
    of its typical predicted variance. Reconstruction divides its residuals by the predicted
    variance, so with raw residuals the witnesses would push harder, relative to reconstruction,
    the broader the prediction, until purification diverged. The scale is one number per channel
    rather than the variance of each prediction, because a scale that changed with the predictor
    could correlate with the confounder and bias the causal prediction. See `sip-td-error-circuit`
    in the thesis.
    """

    prediction_map: GaussianNeuralProjection
    witnesses: Witnesses
    discount: FixedParameter[JaxRealArray]  # scalar
    uncertainty_weight: MetaParameter  # shape (n,), nonnegative
    variance_scale: LogWeightParameter  # shape (n,)
    last_predictor_index: eqx.nn.StateIndex[InstrumentedMessage]
    fixed_uncertainty_weight: bool = eqx.field(static=True, default=False)

    @classmethod
    def create(
        cls,
        n: int,
        *,
        predictor_features: int,
        discount: float,
        td_settings: TDSettings,
        causal_gain: float,
        streams: Mapping[str, RngStream],
    ) -> TDError:
        return TDError(
            prediction_map=GaussianNeuralProjection.create(
                in_features=predictor_features,
                out_features=n,
                hidden_features=td_settings.prediction_hidden_features,
                streams=streams,
            ),
            witnesses=Witnesses.create(
                n,
                instrument_features=predictor_features,
                settings=td_settings,
                causal_gain=causal_gain,
                streams=streams,
            ),
            discount=FixedParameter(jnp.asarray(discount, dtype=jnp.float64)),
            uncertainty_weight=multiplier_parameter(
                jnp.full(n, td_settings.uncertainty_weight, dtype=jnp.float64)
            ),
            variance_scale=log_weight_parameter(jnp.ones(n, dtype=jnp.float64)),
            last_predictor_index=eqx.nn.StateIndex(InstrumentedMessage.initial(predictor_features)),
            fixed_uncertainty_weight=td_settings.fixed_uncertainty_weight,
        )

    def step(
        self,
        state: eqx.nn.State,
        *,
        reward_observation: NormalNP,
        predictor: InstrumentedMessage,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, TDErrorOutputs]:
        """Score the previous step's value prediction against the current bootstrap target.

        Evaluate the prediction and both witnesses on the stored predictor so the witnesses test
        the instruments associated with the prediction being scored. Return the difference between
        the target mean and the delayed prediction mean as advantage, and save the current
        predictor for the next step. Reward features have unit gain. The uncertainty loss
        weights each channel's delayed variance by that channel's uncertainty weight. Unless the
        weights are fixed, the loss adds their meta-loss, summed over channels. The loss also fits
        the variance scales.
        """
        delayed = state.get(self.last_predictor_index)
        delayed_prediction = self._predict(delayed.observation)
        current_prediction = self._predict(predictor.observation)

        moments = self._moments(reward_observation, current_prediction, delayed_prediction)
        integral, proportional = self.witnesses.infer(
            delayed.instrument, streams=streams, inference=inference
        )

        def score(prediction: NormalVP) -> tuple[JaxRealArray, WitnessObjectives]:
            """Return the reconstruction loss and witness objectives of a delayed prediction."""
            objectives = self.witnesses.score(
                self._scaled_residuals(moments.bootstrap, prediction),
                integral_witness=integral,
                proportional_witness=proportional,
                gain=None,
            )
            return jnp.sum(moments.bootstrap.cross_entropy(prediction)), objectives

        reconstruction_loss, objectives = score(moments.delayed)
        uncertainty_loss = jnp.vecdot(self.uncertainty_weight.setting, moments.delayed.variance)
        calibration_excess = self._calibration_excess(moments.delayed, score)
        variance_scale_loss = self._variance_scale_loss(moments.delayed)
        loss = reconstruction_loss + uncertainty_loss + variance_scale_loss
        if not self.fixed_uncertainty_weight:
            loss += jnp.vecdot(self.uncertainty_weight.value, calibration_excess)

        advantage = moments.bootstrap.mean - moments.delayed.mean

        new_state = state.set(self.last_predictor_index, predictor)

        return new_state, TDErrorOutputs(
            advantage=advantage,
            reconstruction_loss=reconstruction_loss,
            uncertainty_loss=uncertainty_loss,
            calibration_excess=calibration_excess,
            variance_scale_loss=variance_scale_loss,
            objectives=objectives,
            loss=loss + objectives.loss,
        )

    def _scaled_residuals(self, target: NormalVP, prediction: NormalVP) -> JaxRealArray:
        """Return the witness residuals in units of each channel's variance scale, shape (n, 2).

        The mean residual is divided by the scale's square root and the variance residual by the
        scale.
        """
        scale = self.variance_scale.weight
        return witness_residuals(target, prediction) / jnp.stack([jnp.sqrt(scale), scale], axis=-1)

    def _variance_scale_loss(self, delayed: NormalVP) -> JaxRealArray:
        """Return the loss that fits each scale c to its channel's mean predicted variance.

        The loss Σ_i (log c_i + σ²_i / c_i), with σ²_i held fixed, is least where c_i is the mean
        of σ²_i. A variance far above its scale gives a large gradient, so the scale catches up
        with a prediction that broadens before the witnesses' push on it can grow.
        """
        log_scale = self.variance_scale.value
        variance = jax.lax.stop_gradient(delayed.variance)
        return jnp.sum(log_scale + variance * jnp.exp(-log_scale))

    @staticmethod
    def _calibration_excess(
        delayed: NormalVP,
        score: Callable[[NormalVP], tuple[JaxRealArray, WitnessObjectives]],
    ) -> JaxRealArray:
        """Return each channel's calibration excess ρ, shape (n,), with gradients stopped."""
        mean = jax.lax.stop_gradient(delayed.mean)
        variance = jax.lax.stop_gradient(delayed.variance)

        def other_losses(variance: JaxRealArray) -> JaxRealArray:
            reconstruction_loss, objectives = score(NormalVP(mean, variance))
            return reconstruction_loss + objectives.confounding_objective

        push = jax.grad(other_losses)(variance)
        return jax.lax.stop_gradient(-2.0 * variance * push)

    def _predict(self, predictor_observations: NormalNP) -> NormalNP:
        """Predict return with the predictor observations held fixed.

        The features that supplied the observations learn from their own goals rather than from
        the TD reconstruction loss and confounding objective. See `sip-td-error-circuit` in the
        thesis.
        """
        return self.prediction_map.infer(jax.lax.stop_gradient(predictor_observations))

    def _moments(
        self,
        reward_observation: NormalNP,
        current_prediction: NormalNP,
        delayed_prediction: NormalNP,
    ) -> _Moments:
        """Form a fixed Gaussian target from observed reward and discounted current value.

        Add the variances as for independent terms, scaling value variance by the squared
        discount. Stop gradients through both target terms so the fit updates the delayed
        prediction.
        """
        reward = reward_observation.to_precision_parametrization()
        current = current_prediction.to_variance_parametrization()
        gamma = self.discount.value
        bootstrap = NormalVP(
            reward.mean + gamma * current.mean,
            variance_from_precision(reward.precision) + jnp.square(gamma) * current.variance,
        )
        return _Moments(
            bootstrap=jax.lax.stop_gradient(bootstrap),
            delayed=delayed_prediction.to_variance_parametrization(),
        )
