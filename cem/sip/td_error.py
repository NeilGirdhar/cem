"""SIP TD-error circuit: bootstrap TD reward prediction with integral and proportional witnesses."""

from collections.abc import Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
from efax import NormalNP, NormalVP
from tjax import JaxRealArray, RngStream

from cem.framework.graph import FixedParameter
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.losses import SIPLossOutputs
from cem.sip.messages import InstrumentedMessage, variance_from_precision
from cem.sip.parameters import MetaParameter, multiplier_parameter
from cem.sip.settings import TDSettings
from cem.sip.witness import Witnesses, WitnessObjectives, witness_residuals


class TDErrorOutputs(SIPLossOutputs):
    """The advantage signal and the objectives for value prediction and its witnesses."""

    advantage: JaxRealArray  # shape (n,); outgoing TD-error mean signal
    reconstruction_loss: JaxRealArray  # scalar
    uncertainty_loss: JaxRealArray  # scalar
    calibration_excess: JaxRealArray  # scalar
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
    uncertainty weight keeps the first without the second. Its signal is the calibration excess,
    the bootstrap target's expected squared distance from the delayed prediction's mean over the
    predicted variance, less one:

        ((μ_boot - μ)² + σ²_boot) / σ² - 1.

    Its conditional mean is zero where the variance is calibrated, negative where the prediction
    is too broad, and positive where it is too narrow. The weight descends the meta-loss ω e for
    weight ω and calibration excess e, held fixed, so it grows while the prediction is too broad
    and falls while it is too narrow. Since any positive weight makes the variance too narrow, the
    weight falls to zero once the prediction is calibrated. See `sip-td-error-circuit` in the
    thesis.
    """

    prediction_map: GaussianNeuralProjection
    witnesses: Witnesses
    discount: FixedParameter[JaxRealArray]  # scalar
    uncertainty_weight: MetaParameter  # scalar, nonnegative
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
                streams=streams,
            ),
            discount=FixedParameter(jnp.asarray(discount, dtype=jnp.float64)),
            uncertainty_weight=multiplier_parameter(td_settings.uncertainty_weight),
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
        predictor for the next step. Reward features have unit gain. The loss weights the
        uncertainty loss by the uncertainty weight and, unless that weight is fixed, adds its
        meta-loss.
        """
        delayed = state.get(self.last_predictor_index)
        delayed_prediction = self._predict(delayed.observation)
        current_prediction = self._predict(predictor.observation)

        moments = self._moments(reward_observation, current_prediction, delayed_prediction)
        residuals = witness_residuals(moments.bootstrap, moments.delayed)

        reconstruction_loss = jnp.sum(moments.bootstrap.cross_entropy(moments.delayed))
        uncertainty_loss = jnp.sum(moments.delayed.variance)
        calibration_excess = jax.lax.stop_gradient(
            jnp.mean(
                (
                    jnp.square(moments.bootstrap.mean - moments.delayed.mean)
                    + moments.bootstrap.variance
                )
                / moments.delayed.variance
                - 1.0
            )
        )
        loss = reconstruction_loss + self.uncertainty_weight.setting * uncertainty_loss
        if not self.fixed_uncertainty_weight:
            loss += self.uncertainty_weight.value * calibration_excess
        objectives = self.witnesses.objectives(
            residuals, delayed.instrument, gain=None, streams=streams, inference=inference
        )

        advantage = moments.bootstrap.mean - moments.delayed.mean

        new_state = state.set(self.last_predictor_index, predictor)

        return new_state, TDErrorOutputs(
            advantage=advantage,
            reconstruction_loss=reconstruction_loss,
            uncertainty_loss=uncertainty_loss,
            calibration_excess=calibration_excess,
            objectives=objectives,
            loss=loss + objectives.loss,
        )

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
