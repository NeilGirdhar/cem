"""Training signals for an emitter’s observation projection."""

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
from efax import NormalNP
from jax.lax import stop_gradient
from tjax import JaxRealArray, RngStream
from tjax.filtering import DelayLine, StagedFilter

from cem.framework.graph import FixedParameter
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.losses import SIPLossOutputs
from cem.sip.messages import InstrumentedMessage
from cem.sip.parameters import MetaParameter, multiplier_parameter


def predictor_substrate(predictor: InstrumentedMessage) -> NormalNP:
    """Return the predictor observations with their paired instruments' means subtracted.

    The substrate removes the parents' experimental displacements from their observations, so a
    baseline that reads it cannot see the experiment that the feature inherits. Each observation
    keeps its precision, and an absent instrument subtracts nothing. See `sip-credit-architecture`
    in the thesis.
    """
    observation = predictor.observation
    displacement = predictor.instrument.mean()
    # Shifting the mean by -d at fixed precision κ adds -κ d = 2 η₂ d to the first natural
    # parameter, which stays defined for an absent observation.
    return NormalNP(
        observation.mean_times_precision + 2.0 * observation.negative_half_precision * displacement,
        observation.negative_half_precision,
    )


# The default weights of mean shrinkage and precision shrinkage. Mean shrinkage pulls the raw mean
# toward zero and precision shrinkage pulls the raw precision toward one, the unit scale that every
# SIP message assumes. For unit experiments, whose squared quadratic experiment averages about 2,
# the precision shrinkage weight biases precision credit's fixed point toward one by about 5%.
MEAN_SHRINKAGE = 1.0
PRECISION_SHRINKAGE = 0.025


class RetainedEmission(eqx.Module):
    """What an arriving goal needs from the emission it follows.

    The credit circuit passes the whole record through its lag filter, so the goal reads the
    record of the emission one step before it. `weight` is one for every emission, so its filtered
    value is zero when no emission precedes the goal. `linear_experiment` is each channel's
    instrument mean times its precision, and `quadratic_experiment` is its squared instrument
    mean less the expected total variance at the emission's substrate. Both use the instrument
    before gain. The goal moment fit uses both experiments and the emission's gain. The goal
    baseline and the goal moment map read `predictor_substrate`.
    """

    weight: JaxRealArray  # scalar
    linear_experiment: JaxRealArray
    quadratic_experiment: JaxRealArray
    gain: JaxRealArray
    predictor_substrate: NormalNP


class CreditEmission(eqx.Module):
    """One emission's credit cotangents, its total variance loss, and the record its goal will read.

    None of these needs the goal, so the emitter applies them at emission.
    `moment_contribution` and `precision_contribution` are the raw-mean and raw-precision
    cotangents of moment and precision credit, which the observation projection pulls back. Both
    come from the goal moment map's gated predictions for this emission's substrate.
    `shrinkage_cotangent` is shrinkage credit in raw-mean coordinates: the descent cotangent of the
    mean shrinkage loss λ γ κ μ² / 2, for mean shrinkage weight λ, gain γ, raw precision κ, and
    raw mean μ. `precision_shrinkage_cotangent` is shrinkage credit in raw-precision coordinates:
    the descent cotangent of the precision shrinkage loss λ_κ γ (κ - 1)² / 2, for precision
    shrinkage weight λ_κ, which pulls κ toward one, so precision settles there where no experiment
    informs it.
    `total_variance_loss` fits the goal moment map's expected total variance, ungated, to the
    expected square of the noised instrument mean. See `sip-credit-architecture` in the thesis.
    """

    moment_contribution: JaxRealArray
    precision_contribution: JaxRealArray
    shrinkage_cotangent: JaxRealArray
    precision_shrinkage_cotangent: JaxRealArray
    total_variance_loss: JaxRealArray  # scalar
    retained: RetainedEmission


class CreditOutputs(SIPLossOutputs):
    """The goal residual and the losses that fit the goal baseline and the goal moments.

    The baseline goal residual forms the goal moment map's targets and is held fixed, so the moment
    fit does not train the baseline. The loss is the sum of the two fits.
    """

    baseline_goal_residual: JaxRealArray  # scalar
    goal_baseline_loss: JaxRealArray  # scalar
    goal_moment_loss: JaxRealArray  # scalar


class Credit(eqx.Module):
    """Assign credit to an emitter's experiments and fit the maps that predict the goal.

    Each step has two phases, which are separate methods:

    - `emit` forms the current emission's credit and total variance loss. Neither needs a goal.
    - `credit` scores the goal that arrives at this step against the previous emission, which the
      lag filter retains, and fits the goal baseline and goal moments to it. It then retains the
      current emission for the next step's goal.

    Most features run the two phases back to back through `Emitter.step`, because their goal is
    already known when they emit. Prospects cannot: their goal is the TD feature's dissonance,
    which the TD feature computes from the prospects' messages within the same step. So
    `RewardCritic.step` calls `emit` on every prospect, runs the TD feature on the emitted
    messages, and only then calls `credit` on each prospect with the resulting dissonance. The
    phases must therefore stay separable: `emit` must not depend on the goal, and `credit` must
    use only what `emit` returned and the lag filter's state. See `sip-credit-circuit` in the
    thesis.

    From the retained emission's predictor substrate, the goal baseline predicts the goal, and the
    goal moment map predicts each channel's linear and quadratic goal moments per unit of gain:
    how the baseline goal residual moves with the linear and quadratic experiments. The moment
    map's linear and quadratic predictions are gated by the emission's gain, so an emission with
    zero gain teaches them nothing. The map also predicts each channel's expected total variance,
    the expected squared instrument mean, which centres the quadratic experiment; it is fitted at
    emission, ungated, and no goal enters it. The arriving goal reaches the observation map only
    through the linear and quadratic moments, so no goal level that the substrate cannot predict
    enters credit, and moment and precision credit vanish where there are no experiments.

    The mean and precision shrinkage weights are metaparameters.
    """

    lag_filter: FixedParameter[StagedFilter]
    goal_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection
    state_index: eqx.nn.StateIndex[RetainedEmission]  # leaves carry the filter's stage axis
    mean_shrinkage: MetaParameter  # scalar, nonnegative
    precision_shrinkage: MetaParameter  # scalar, nonnegative

    @classmethod
    def create(
        cls,
        n: int,
        *,
        substrate_features: int,
        streams: Mapping[str, RngStream],
    ) -> Credit:
        """Build a credit circuit for `n` channels whose maps read a substrate of the given width.

        See `from_maps`.
        """

        def substrate_map(out_features: int) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=substrate_features, out_features=out_features, streams=streams
            )

        return Credit.from_maps(substrate_map(1), substrate_map(3 * n))

    @classmethod
    def from_maps(
        cls,
        goal_baseline_map: GaussianNeuralProjection,
        goal_moment_map: GaussianNeuralProjection,
    ) -> Credit:
        """Start with no retained emissions and the default shrinkage weights.

        Both maps read the predictor substrate. The goal baseline map emits one component, and the
        goal moment map emits each observation channel's linear moment, then each channel's
        quadratic moment, then each channel's expected total variance.
        """
        substrate_features = goal_baseline_map.in_features
        if goal_moment_map.in_features != substrate_features:
            msg = "The goal baseline and goal moment maps must read the same predictor substrate"
            raise ValueError(msg)
        if goal_moment_map.out_features % 3:
            msg = (
                "The goal moment map must emit a linear moment, a quadratic moment, and an "
                "expected total variance per channel"
            )
            raise ValueError(msg)
        # Read before it is updated, a one-slot delay line holds the previous step's emission, so
        # each goal fits the goal baseline and goal moments to the emission one step before it.
        lag_filter = DelayLine(jnp.ones(1, dtype=jnp.float64))
        absent = jnp.zeros(substrate_features, dtype=jnp.float64)
        channels = jnp.zeros(goal_moment_map.out_features // 3, dtype=jnp.float64)
        template = RetainedEmission(
            weight=jnp.zeros((), dtype=jnp.float64),
            linear_experiment=channels,
            quadratic_experiment=channels,
            gain=channels,
            predictor_substrate=NormalNP(absent, absent),
        )
        return Credit(
            lag_filter=FixedParameter(lag_filter),
            goal_baseline_map=goal_baseline_map,
            goal_moment_map=goal_moment_map,
            state_index=eqx.nn.StateIndex(lag_filter.init(template)),
            mean_shrinkage=multiplier_parameter(MEAN_SHRINKAGE),
            precision_shrinkage=multiplier_parameter(PRECISION_SHRINKAGE),
        )

    def goal_moments(self, substrate: NormalNP) -> tuple[JaxRealArray, JaxRealArray, JaxRealArray]:
        """Return each channel's linear and quadratic goal moments, and expected total variance.

        The goal moments are per unit of gain.
        """
        moments = self.goal_moment_map.infer(substrate).mean()
        channels = moments.shape[-1] // 3
        return (
            moments[..., :channels],
            moments[..., channels : 2 * channels],
            moments[..., 2 * channels :],
        )

    def emit(
        self,
        *,
        gain: JaxRealArray | None,
        noised_instrument: NormalNP,
        predictor: InstrumentedMessage,
        raw_observation: NormalNP,
    ) -> CreditEmission:
        """Form this emission's credit and total variance loss, and record its experiment.

        Moment credit is the gain times the linear goal moment. Precision credit descends the
        squared error of the quadratic goal model, whose prediction falls by κ γ c / 2 for raw
        precision κ and quadratic experiment c. Its descent cotangent on κ is -γ c (r + κ γ c / 2)
        / 2 for goal residual r. Replacing c r by the gated quadratic moment γ q and dividing by
        the positive gain gives -γ (q + κ c² / 2) / 2, whose fixed point puts κ at the goal's
        curvature per unit of gain. The second term is the model's own curvature, which holds no
        goal and uses this emission's experiment. Precision shrinkage pulls the raw precision toward
        one, so with precision credit the fixed point is a weighted average of the fitted curvature
        and one. Mean shrinkage pulls the raw mean toward zero with the emission's gain-weighted raw
        precision, scaled by the mean shrinkage weight. The expected total variance is fitted,
        ungated, to this emission's squared instrument mean, so it estimates E[squared instrument
        mean | S].
        """
        instrument = noised_instrument.to_precision_parametrization()
        raw = raw_observation.to_precision_parametrization()
        gain = jnp.broadcast_to(1.0 if gain is None else gain, instrument.mean.shape)
        substrate = predictor_substrate(predictor)
        linear_moment, quadratic_moment, total_variance = self.goal_moments(
            stop_gradient(substrate)
        )
        # The expected total variance at this substrate centres the squared instrument mean, so the
        # quadratic experiment compares this experiment's size with the typical size here, whether
        # the variation is inherited or local. Where there are no experiments, both are zero.
        squared_experiment = jnp.square(instrument.mean)
        quadratic_experiment = stop_gradient(squared_experiment - total_variance)
        model_curvature = 0.5 * raw.precision * jnp.square(quadratic_experiment)
        return CreditEmission(
            moment_contribution=stop_gradient(gain * linear_moment),
            precision_contribution=stop_gradient(
                -0.5 * gain * (quadratic_moment + model_curvature)
            ),
            shrinkage_cotangent=-self.mean_shrinkage.setting * gain * raw.precision * raw.mean,
            precision_shrinkage_cotangent=-self.precision_shrinkage.setting
            * gain
            * (raw.precision - 1.0),
            total_variance_loss=0.5
            * jnp.sum(jnp.square(total_variance - stop_gradient(squared_experiment))),
            retained=RetainedEmission(
                weight=jnp.ones((), dtype=jnp.float64),
                linear_experiment=instrument.precision * instrument.mean,
                quadratic_experiment=quadratic_experiment,
                gain=gain,
                predictor_substrate=substrate,
            ),
        )

    def credit(
        self, state: eqx.nn.State, emission: CreditEmission, goal: JaxRealArray
    ) -> tuple[eqx.nn.State, CreditOutputs]:
        """Score the arriving goal against the retained emission, then retain this emission.

        The goal baseline is fitted to the goal from the retained emission's substrate. The goal
        moment fit predicts each channel's targets, the retained linear and quadratic experiments
        times the baseline goal residual, by the gain times the map's moments, with the targets
        held fixed. At fixed substrate, each minimizer is E[γ e r | S] / E[γ² | S], where e is the
        experiment and r the baseline goal residual. When the goal's response scales with gain,
        this is the moment per unit of gain, so the gated prediction is the moment at this gain.
        Each fit is weighted by the record's weight, so a goal that follows no emission, such as the
        first, contributes zero to these losses.
        """
        lag_filter = self.lag_filter.value
        filter_state = state.get(self.state_index)
        retained = stop_gradient(lag_filter.value(filter_state))
        substrate = retained.predictor_substrate
        goal_baseline = self.goal_baseline_map.infer(substrate).mean().reshape(())
        linear_moment, quadratic_moment, _ = self.goal_moments(substrate)
        baseline_goal_residual = stop_gradient(goal) - goal_baseline
        residual = stop_gradient(baseline_goal_residual)
        linear_residual = retained.gain * linear_moment - retained.linear_experiment * residual
        quadratic_residual = (
            retained.gain * quadratic_moment - retained.quadratic_experiment * residual
        )
        new_state = state.set(self.state_index, lag_filter.update(filter_state, emission.retained))
        weight = retained.weight
        goal_baseline_loss = 0.5 * weight * jnp.square(baseline_goal_residual)
        goal_moment_loss = (
            0.5
            * weight
            * (jnp.sum(jnp.square(linear_residual)) + jnp.sum(jnp.square(quadratic_residual)))
        )
        return new_state, CreditOutputs(
            baseline_goal_residual=residual,
            goal_baseline_loss=goal_baseline_loss,
            goal_moment_loss=goal_moment_loss,
            loss=goal_baseline_loss + goal_moment_loss,
        )
