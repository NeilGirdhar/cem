"""Training signals for an emitter’s observation projection."""

from typing import Self

import equinox as eqx
import jax.numpy as jnp
from efax import NormalNP
from jax.lax import stop_gradient
from tjax import JaxRealArray
from tjax.filtering import DelayLine, StagedFilter

from cem.framework.graph import FixedParameter
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.messages import InstrumentedMessage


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


class RetainedEmission(eqx.Module):
    """What an arriving goal needs from the emission it follows.

    The credit circuit passes the whole record through its lag filter, so the goal reads the
    record of the emission one step before it. `weight` is one for every emission, so its filtered
    value is zero when no emission precedes the goal. `quadratic_cost` weights the squared
    experimental displacements by raw precision. `linear_experiment` is each channel's instrument
    mean times its precision, before gain, and `gain` is each channel's gain; the goal moment fit
    uses both. The baselines and the goal moment map read `predictor_substrate`.
    """

    weight: JaxRealArray  # scalar
    quadratic_cost: JaxRealArray  # scalar
    linear_experiment: JaxRealArray
    gain: JaxRealArray
    predictor_substrate: NormalNP


class CreditEmission(eqx.Module):
    """One emission's contributions, shrinkage cotangent, and the record its goal will read.

    `moment_contribution` and `precision_contribution` are the raw-mean and raw-precision
    cotangents that the observation projection pulls back and records. `shrinkage_cotangent` is
    shrinkage credit in raw-mean coordinates: the descent cotangent of the mean shrinkage loss,
    whose weight is the emission's gain-weighted raw precision. Moment credit is the goal moment
    map's gated prediction: the gain times the linear goal moment per unit of gain that the map
    estimates from this emission's substrate. See `sip-eligibility-traces` in the thesis.
    """

    precision_contribution: JaxRealArray
    shrinkage_cotangent: JaxRealArray
    moment_contribution: JaxRealArray
    retained: RetainedEmission


class CreditOutputs(eqx.Module):
    """The residuals that scale the recorded cotangents and the losses that train the baselines.

    The quadratic goal residual scales precision credit, and the baseline goal residual forms the
    goal moment map's targets. Both are held fixed, so credit does not train the baselines. The
    goal moment loss trains the goal moment map.
    """

    baseline_goal_residual: JaxRealArray  # scalar
    quadratic_goal_residual: JaxRealArray  # scalar
    goal_baseline_loss: JaxRealArray  # scalar
    quadratic_cost_loss: JaxRealArray  # scalar
    goal_moment_loss: JaxRealArray  # scalar


class Credit(eqx.Module):
    """Assign credit to an emitter's experiments when later goals arrive.

    Each step has two phases. `emit` records the current emission's contributions, and `credit`
    pairs an arriving goal with the emission that the lag filter retains. A circuit whose goal
    arrives later in the step can run the phases apart. The goal baseline predicts the goal, and
    the quadratic cost baseline predicts the experiment's cost, both from the retained emission's
    predictor substrate. See `sip-credit-circuit` in the thesis.

    The goal moment map estimates, from the same substrate, each channel's linear goal moment per
    unit of gain: how the baseline goal residual moves with the linear experiment. Its prediction is
    gated by the emission's gain, so an emission with zero gain teaches it nothing. Moment credit
    records that gated prediction at emission, so its expected update does not depend on goal
    levels that the substrate cannot predict, and it vanishes where there are no experiments. The
    emitter applies moment credit as its mean credit.
    """

    lag_filter: FixedParameter[StagedFilter]
    goal_baseline_map: GaussianNeuralProjection
    quadratic_cost_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection
    state_index: eqx.nn.StateIndex[RetainedEmission]  # leaves carry the filter's stage axis

    @classmethod
    def create(
        cls,
        goal_baseline_map: GaussianNeuralProjection,
        quadratic_cost_baseline_map: GaussianNeuralProjection,
        goal_moment_map: GaussianNeuralProjection,
    ) -> Self:
        """Start with no retained emissions.

        All three maps read the predictor substrate. Each baseline map emits one component for its
        scalar target, and the goal moment map emits one moment per observation channel.
        """
        substrate_features = goal_baseline_map.in_features
        if {quadratic_cost_baseline_map.in_features, goal_moment_map.in_features} != {
            substrate_features
        }:
            msg = "The baseline and goal moment maps must read the same predictor substrate"
            raise ValueError(msg)
        # Read before it is updated, a one-slot delay line holds the previous step's drift, so each
        # goal credits only the emission one step before it. See `cotangent-training-link` in the
        # thesis.
        lag_filter = DelayLine(jnp.ones(1, dtype=jnp.float64))
        absent = jnp.zeros(substrate_features, dtype=jnp.float64)
        scalar = jnp.zeros((), dtype=jnp.float64)
        channels = jnp.zeros(goal_moment_map.out_features, dtype=jnp.float64)
        template = RetainedEmission(
            weight=scalar,
            quadratic_cost=scalar,
            linear_experiment=channels,
            gain=channels,
            predictor_substrate=NormalNP(absent, absent),
        )
        return cls(
            lag_filter=FixedParameter(lag_filter),
            goal_baseline_map=goal_baseline_map,
            quadratic_cost_baseline_map=quadratic_cost_baseline_map,
            goal_moment_map=goal_moment_map,
            state_index=eqx.nn.StateIndex(lag_filter.init(template)),
        )

    def emit(
        self,
        *,
        gain_observation: NormalNP | None,
        noised_instrument: NormalNP,
        predictor: InstrumentedMessage,
        raw_observation: NormalNP,
    ) -> CreditEmission:
        """Record this emission's contributions, cost, substrate, and shrinkage cotangent.

        Apply gain once to the precision contribution. The quadratic cost weights the gain-weighted
        squared displacement by raw precision, and the shrinkage weight is the emission's
        gain-weighted raw precision. Moment credit gates the linear goal moment estimated from
        this emission's substrate by the emission's gain.
        """
        instrument = noised_instrument.to_precision_parametrization()
        raw = raw_observation.to_precision_parametrization()
        gain = jnp.broadcast_to(
            1.0 if gain_observation is None else gain_observation.mean(), instrument.mean.shape
        )
        substrate = predictor_substrate(predictor)
        moment = self.goal_moment_map.infer(stop_gradient(substrate)).mean()
        quadratic_contribution = gain * jnp.square(instrument.mean)
        return CreditEmission(
            precision_contribution=-0.5 * quadratic_contribution,
            shrinkage_cotangent=-gain * raw.precision * raw.mean,
            moment_contribution=stop_gradient(gain * moment),
            retained=RetainedEmission(
                weight=jnp.ones((), dtype=jnp.float64),
                quadratic_cost=0.5 * jnp.sum(raw.precision * quadratic_contribution),
                linear_experiment=instrument.precision * instrument.mean,
                gain=gain,
                predictor_substrate=substrate,
            ),
        )

    def credit(
        self, state: eqx.nn.State, emission: CreditEmission, goal: JaxRealArray
    ) -> tuple[eqx.nn.State, CreditOutputs]:
        """Score the arriving goal against the retained emission, then retain this emission.

        The goal baseline is fitted to the goal and the quadratic cost baseline to the retained
        emission's cost, both read from that emission's substrate. Each fit holds its target and
        the retained record fixed and is weighted by the record's weight, so a goal that follows no
        emission, such as the first, trains nothing.

        The goal moment fit predicts each channel's target, the retained linear experiment times
        the baseline goal residual, by the gain times the map's moment, with the target held fixed.
        At fixed substrate, its minimizer is E[γ e r | S] / E[γ² | S], where e is the linear
        experiment and r the baseline goal residual. When the goal's response scales with gain,
        this is the moment per unit of gain, so the gated prediction is the moment at this gain.
        """
        lag_filter = self.lag_filter.value
        filter_state = state.get(self.state_index)
        retained = stop_gradient(lag_filter.value(filter_state))
        substrate = retained.predictor_substrate
        goal_baseline = self.goal_baseline_map.infer(substrate).mean().reshape(())
        cost_baseline = self.quadratic_cost_baseline_map.infer(substrate).mean().reshape(())
        moment = self.goal_moment_map.infer(substrate).mean()
        baseline_goal_residual = stop_gradient(goal) - goal_baseline
        cost_residual = retained.quadratic_cost - cost_baseline
        moment_target = retained.linear_experiment * stop_gradient(baseline_goal_residual)
        moment_residual = retained.gain * moment - moment_target
        new_state = state.set(self.state_index, lag_filter.update(filter_state, emission.retained))
        weight = retained.weight
        return new_state, CreditOutputs(
            baseline_goal_residual=stop_gradient(baseline_goal_residual),
            quadratic_goal_residual=stop_gradient(baseline_goal_residual + cost_residual),
            goal_baseline_loss=0.5 * weight * jnp.square(baseline_goal_residual),
            quadratic_cost_loss=0.5 * weight * jnp.square(cost_residual),
            goal_moment_loss=0.5 * weight * jnp.sum(jnp.square(moment_residual)),
        )
