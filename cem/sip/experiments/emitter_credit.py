"""Emitter and credit experiments: whether credit moves observations along their causal effects.

See `sip.md`, tests 9–12 and the follow-up to test 13. Test 10 has two commands,
`sip-inherited-credit` and `sip-inherited-credit-limits`.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, replace
from typing import Any, override

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from efax import NormalNP, NormalPP
from jax import tree
from optuna.distributions import FloatDistribution, IntDistribution
from tjax import JaxRealArray, KeyArray, RngStream, create_streams
from tjax.dataclasses import field

from cem.framework.graph import Model, ModelResult, NodeConfiguration
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import (
    Inference,
    InferenceResult,
    Telemetries,
    Telemetry,
)
from cem.framework.solver import Solver, float_field, int_field
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import (
    PRECISION_SHRINKAGE,
    PRIOR_PRECISION,
    Credit,
    CreditEmission,
    CreditOutputs,
)
from cem.sip.emitter import Emitter, ObservationCoordinates
from cem.sip.messages import InstrumentedMessage

from .common import SEED_COUNT, SeededExperiment, bar_chart, seed_runs, with_output_weight
from .datasets import (
    FEATURE_OBSERVATION_VARIANCE,
    DirectCreditProblem,
    DirectCreditState,
    InheritedCreditProblem,
    InheritedCreditState,
    SharedParameterProblem,
    SharedParameterState,
)
from .scenarios import DirectCreditScenario, InheritedCreditScenario, SharedParameterScenario

_FEATURE_NODE = "feature"


class DirectCreditConfiguration(NodeConfiguration):
    """One emission's gain, value, goal, and goal residual, and parameter vectors for the map.

    The goal residual is the goal minus the fitted goal baseline. Each vector flattens the
    observation map's trainable parameters in leaf order. The mean credit is the goal residual
    times the per-emission mean drift, the rule that moment credit replaced. The moment credit is
    the pulled-back gain times the goal moment, which the emitter records. The shrinkage credit is
    the update that mean shrinkage contributes. The observational credit pairs the same residual
    with the emitted value in place of the instrument. The Jacobian is the derivative of the raw
    mean with respect to the parameters. The instrument is the noised instrument's mean before
    gain, and the substrate is the predictor substrate's mean, zero when the substrate is empty.
    The quadratic moment is the goal moment map's quadratic moment per unit of gain, and the
    quadratic experiment is the squared instrument mean less the expected total variance. The local
    variance is the variance of the emitter's local draw.
    """

    gain: JaxRealArray  # scalar
    value: JaxRealArray  # scalar
    goal: JaxRealArray  # scalar
    goal_residual: JaxRealArray  # scalar
    local_variance: JaxRealArray  # scalar
    mean_credit: JaxRealArray  # (p,)
    moment_credit: JaxRealArray  # (p,)
    shrinkage_credit: JaxRealArray  # (p,)
    observational_credit: JaxRealArray  # (p,)
    mean_jacobian: JaxRealArray  # (p,)
    instrument: JaxRealArray  # scalar
    substrate: JaxRealArray  # scalar
    quadratic_moment: JaxRealArray  # scalar
    quadratic_experiment: JaxRealArray  # scalar


def _flatten(parameters: eqx.Module) -> JaxRealArray:
    return jnp.concatenate([jnp.ravel(leaf) for leaf in tree.leaves(parameters)])


class _Measurement(eqx.Module):
    """One emission's credit measurements and the losses that fit its maps.

    The goal residual is the goal minus the fitted goal baseline. The instrument is the noised
    instrument's mean before gain, and the substrate is the predictor substrate's mean. The goal
    moment and the quadratic moment are the goal moment map's estimates from that substrate, per
    unit of gain, and the quadratic experiment is the squared instrument mean less the expected
    total variance. The local variance is the variance of the emitter's local draw. Each vector
    flattens the observation map's trainable parameters in leaf order:
    - mean credit is the goal residual times the per-emission mean drift, the rule that moment
      credit replaced;
    - moment credit is the pulled-back gain times the goal moment, which the emitter records;
    - the mean drift is the pulled-back gain times the instrument's mean and precision;
    - raw-goal credit is the goal itself times that drift;
    - shrinkage credit is the update that mean shrinkage contributes;
    - observational credit pairs the goal residual with the emitted value in place of the
      instrument;
    - the Jacobian is the derivative of the raw mean with respect to the parameters.
    """

    gain: JaxRealArray  # scalar
    value: JaxRealArray  # scalar
    goal: JaxRealArray  # scalar
    goal_residual: JaxRealArray  # scalar
    instrument: JaxRealArray  # scalar
    substrate: JaxRealArray  # scalar
    goal_moment: JaxRealArray  # scalar
    quadratic_moment: JaxRealArray  # scalar
    quadratic_experiment: JaxRealArray  # scalar
    local_variance: JaxRealArray  # scalar
    mean_credit: JaxRealArray  # (p,)
    moment_credit: JaxRealArray  # (p,)
    mean_drift: JaxRealArray  # (p,)
    raw_goal_credit: JaxRealArray  # (p,)
    shrinkage_credit: JaxRealArray  # (p,)
    observational_credit: JaxRealArray  # (p,)
    mean_jacobian: JaxRealArray  # (p,)
    credit_map_loss: JaxRealArray  # scalar, the losses of the goal baseline and the goal moment map
    instrument_loss: JaxRealArray  # scalar


def _credit_goal(credit: Credit, emission: CreditEmission, goal: JaxRealArray) -> CreditOutputs:
    """Fit the credit maps to a goal that credits this emission.

    Retain the emission in a fresh lag filter, then score the goal against it, as a sequential
    emitter does when the goal arrives at the next step.
    """
    state = eqx.nn.State(credit)
    state, _ = credit.credit(state, emission, jnp.zeros(()))
    _, outputs = credit.credit(state, emission, goal)
    return outputs


def _measure_credit(
    emitter: Emitter,
    key: KeyArray,
    *,
    content: NormalNP,
    predictor: InstrumentedMessage,
    gain_observation: NormalNP,
    goal_of: Callable[[JaxRealArray], JaxRealArray],
) -> _Measurement:
    """Emit, score the oracle goal at the emitted value, and form each credit vector.

    Compute the cotangents from the emission and fit the goal-dependent losses against its
    oracle goal using the same retained record as a sequential emitter.
    """
    emission = emitter.emit(
        key,
        observation_content=content,
        predictor=predictor,
        gain_observation=gain_observation,
    )
    value = emission.message.observation.mean()[0]
    goal = goal_of(value)
    gain = gain_observation.mean()[0]
    credit_outputs = _credit_goal(emitter.credit, emission.credit_emission, goal)
    goal_residual = credit_outputs.baseline_goal_residual
    _, pullback = emitter.observation_projection.infer(content)

    def pull_back_mean(cotangent: JaxRealArray) -> JaxRealArray:
        (parameters,) = pullback(
            ObservationCoordinates(mean=cotangent, precision=jnp.zeros_like(cotangent))
        )
        return _flatten(parameters)

    instrument = emission.noised_instrument.to_precision_parametrization()
    mean_drift = pull_back_mean(gain * instrument.precision * instrument.mean)
    substrate = emission.credit_emission.retained.predictor_substrate
    return _Measurement(
        gain=gain,
        value=value,
        goal=goal,
        goal_residual=goal_residual,
        instrument=instrument.mean[0],
        substrate=substrate.mean()[0],
        goal_moment=emitter.credit.goal_moments(substrate)[0][0],
        quadratic_moment=emitter.credit.goal_moments(substrate)[1][0],
        quadratic_experiment=emission.credit_emission.retained.quadratic_experiment[0],
        local_variance=emission.local_variance[0],
        mean_credit=goal_residual * mean_drift,
        moment_credit=pull_back_mean(emission.credit_emission.moment_contribution),
        mean_drift=mean_drift,
        raw_goal_credit=goal * mean_drift,
        shrinkage_credit=pull_back_mean(emission.credit_emission.shrinkage_cotangent),
        observational_credit=goal_residual * pull_back_mean(gain * instrument.precision * value),
        mean_jacobian=pull_back_mean(jnp.ones(1)),
        credit_map_loss=credit_outputs.loss + emission.credit_emission.total_variance_loss,
        instrument_loss=emission.variation_loss,
    )


def _parameter_names(emitter: Emitter) -> list[str]:
    """Return the observation map's trainable parameter names in flattened order."""
    trace = emitter.observation_projection.zero_trace()
    names: list[str] = []
    for path, leaf in tree.leaves_with_path(trace):
        name = "".join(str(key) for key in path).removeprefix(".").removesuffix(".value")
        names.extend([name] if leaf.size == 1 else [f"{name}{i}" for i in range(leaf.size)])
    return names


class DirectCreditModel(Model):
    """A controllable emitter whose observation reads the confounder, at a fixed operating point.

    The observation map is affine in the observation content, with the given weight and a zero
    bias. The feature has no parents, so its predictor message is absent. The instrument map's
    weight is zero, so the inherited instrument is the map's initial bias, a standard normal. Each
    emission therefore injects unit-variance noise with a centred, unit-precision instrument. The
    absent predictor leaves the substrate empty, so the fitted goal baseline is the mean goal.

    The model stores the emitter's maps and assembles the emitter for each example, then credits
    the goal to that example's emission alone, as the lag filter does when the goal arrives at the
    next step. Its loss holds the observation and instrument maps fixed, so training fits only the
    credit maps: the goal baseline and the goal moment map.
    """

    observation_map: GaussianNeuralProjection
    instrument_map: GaussianNeuralProjection
    desired_variance_map: GaussianNeuralProjection
    goal_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection
    scenario: DirectCreditScenario = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        scenario: DirectCreditScenario,
        *,
        observation_weight: float,
        streams: Mapping[str, RngStream],
    ) -> DirectCreditModel:
        def projection(out_features: int = 1) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=1, out_features=out_features, streams=streams
            )

        return DirectCreditModel(
            observation_map=with_output_weight(projection(), observation_weight),
            instrument_map=with_output_weight(projection(), 0.0),
            desired_variance_map=with_output_weight(projection(), 0.0),
            goal_baseline_map=projection(),
            goal_moment_map=projection(out_features=3),
            scenario=scenario,
        )

    def emitter(self) -> Emitter:
        """Assemble a controllable emitter from the maps."""
        credit = Credit.from_maps(self.goal_baseline_map, self.goal_moment_map)
        return Emitter.from_maps(
            observation_map=self.observation_map,
            instrument_map=self.instrument_map,
            desired_variance_map=self.desired_variance_map,
            credit=credit,
            controllable=True,
        )

    @override
    def infer(
        self,
        observation: object,
        state: object,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> ModelResult:
        """Measure the emission's credit and fit the baselines to its goal and cost.

        See `_measure_credit`. The loss fits the credit maps.
        """
        assert isinstance(observation, DirectCreditState)
        absent = NormalNP(jnp.zeros(1), jnp.zeros(1))
        measurement = _measure_credit(
            self.emitter(),
            streams["inference"].key(),
            content=observation.content,
            predictor=InstrumentedMessage(absent, absent),
            gain_observation=observation.gain,
            goal_of=lambda value: self.scenario.goal(value, observation.sample),
        )
        configuration = DirectCreditConfiguration(
            gain=measurement.gain,
            value=measurement.value,
            goal=measurement.goal,
            goal_residual=measurement.goal_residual,
            mean_credit=measurement.mean_credit,
            moment_credit=measurement.moment_credit,
            shrinkage_credit=measurement.shrinkage_credit,
            observational_credit=measurement.observational_credit,
            mean_jacobian=measurement.mean_jacobian,
            instrument=measurement.instrument,
            substrate=jnp.zeros(()),
            quadratic_moment=measurement.quadratic_moment,
            quadratic_experiment=measurement.quadratic_experiment,
            local_variance=measurement.local_variance,
        )
        return ModelResult(
            loss=measurement.credit_map_loss,
            configurations=frozendict({_FEATURE_NODE: configuration}),
            state=state,
        )

    def parameter_names(self) -> list[str]:
        """Return the observation map's trainable parameter names in flattened order."""
        return _parameter_names(self.emitter())


class DirectCreditTelemetry(Telemetry):
    """Record every held-out emission's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> DirectCreditConfiguration:
        configuration = inference_result.model_configuration[_FEATURE_NODE]
        assert isinstance(configuration, DirectCreditConfiguration)
        return configuration


@dataclass(frozen=True)
class Alignment:
    """The inner product of an expected update with a gradient, and the angle between them.

    The angle is in degrees. An update ascends the gradient's objective when the inner product is
    positive, that is, when the angle is below 90°.
    """

    inner_product: float
    angle: float

    @classmethod
    def between(cls, update: np.ndarray, gradient: np.ndarray) -> Alignment:
        inner_product = float(update @ gradient)
        cosine = inner_product / float(np.linalg.norm(update) * np.linalg.norm(gradient))
        return Alignment(inner_product, math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))


@dataclass(frozen=True)
class DirectCreditScores:
    """One run's expected credit vectors, the oracle gradients, and their alignments.

    Each expectation is a mean over the run's held-out emissions. The goal responds to the value
    through the gain, so the causal gradient, the derivative of the expected goal with respect to
    the observation map's parameters, is β E[γ ∂μ/∂θ]. The gain-weighted gradient β E[γ² ∂μ/∂θ]
    counts the gain twice; it equals the causal gradient under unit gain.
    The confounded slope is the regression slope of the goal on the emitted value. The goal
    baseline is the fitted baseline's mean on the held-out emissions, for comparison with their
    mean goal.
    """

    confounded_slope: float
    goal_baseline: float
    mean_goal: float
    mean_credit: list[float]
    moment_credit: list[float]
    shrinkage_credit: list[float]
    observational_credit: list[float]
    causal_gradient: list[float]
    gain_weighted_gradient: list[float]
    causal: Alignment  # mean credit and the causal gradient
    gain_weighted: Alignment  # mean credit and the gain-weighted gradient
    moment: Alignment  # moment credit and the causal gradient
    with_shrinkage: Alignment  # moment and shrinkage credit and the causal gradient
    observational: Alignment  # observational credit and the causal gradient


def score_direct_credit_run(run: Run, scenario: DirectCreditScenario) -> DirectCreditScores:
    samples = run.inference_results.telemetries[DirectCreditTelemetry()]
    assert isinstance(samples, DirectCreditConfiguration)

    def vectors(values: JaxRealArray) -> np.ndarray:
        array = np.asarray(values)
        return array.reshape(-1, array.shape[-1])

    gain = np.asarray(samples.gain).ravel()
    value = np.asarray(samples.value).ravel()
    goal = np.asarray(samples.goal).ravel()
    goal_baseline = goal - np.asarray(samples.goal_residual).ravel()
    jacobian = vectors(samples.mean_jacobian)
    mean_credit = vectors(samples.mean_credit).mean(axis=0)
    moment_credit = vectors(samples.moment_credit).mean(axis=0)
    shrinkage_credit = vectors(samples.shrinkage_credit).mean(axis=0)
    observational_credit = vectors(samples.observational_credit).mean(axis=0)
    gain_jacobian = gain[:, np.newaxis] * jacobian
    causal_gradient = scenario.causal_effect * gain_jacobian.mean(axis=0)
    gain_weighted_gradient = scenario.causal_effect * (gain[:, np.newaxis] * gain_jacobian).mean(
        axis=0
    )
    return DirectCreditScores(
        confounded_slope=float(np.cov(goal, value)[0, 1] / np.var(value, ddof=1)),
        goal_baseline=float(goal_baseline.mean()),
        mean_goal=float(goal.mean()),
        mean_credit=mean_credit.tolist(),
        moment_credit=moment_credit.tolist(),
        shrinkage_credit=shrinkage_credit.tolist(),
        observational_credit=observational_credit.tolist(),
        causal_gradient=causal_gradient.tolist(),
        gain_weighted_gradient=gain_weighted_gradient.tolist(),
        causal=Alignment.between(mean_credit, causal_gradient),
        gain_weighted=Alignment.between(mean_credit, gain_weighted_gradient),
        moment=Alignment.between(moment_credit, causal_gradient),
        with_shrinkage=Alignment.between(moment_credit + shrinkage_credit, causal_gradient),
        observational=Alignment.between(observational_credit, causal_gradient),
    )


class DirectCreditSolver(Solver[DirectCreditProblem]):
    """Fit an emitter's credit maps, then measure its credit on held-out samples.

    Training batches fit only the credit maps, at the fixed operating point. Measurement then holds
    them fixed.
    """

    _: KW_ONLY
    scenario: DirectCreditScenario = eqx.field(default_factory=DirectCreditScenario)
    observation_weight: float = eqx.field(static=True, default=1.0)
    training_examples: int = int_field(default=512, domain=IntDistribution(1, 1 << 12, log=True))
    learning_rate: float = float_field(
        default=0.01, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    inference_examples: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))
    inference_batch_size: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))

    @override
    def problem(self) -> DirectCreditProblem:
        return DirectCreditProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        return DirectCreditModel.create(
            self.scenario,
            observation_weight=self.observation_weight,
            streams=streams,
        )


class DirectCreditPlotter(Plotter):
    """Compare each condition's expected credit with the oracle gradients.

    The bars show the angle between each expected update and a gradient. The seed scores record
    the inner products and the vectors, labelled by the parameter names.
    """

    _: KW_ONLY
    conditions: Mapping[str, DirectCreditScenario] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((DirectCreditTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_direct_credit_run(run, scenario) for run in seed_runs(runs, condition)
            ]
            for condition, scenario in self.conditions.items()
        }

        def angles(alignment: Callable[[DirectCreditScores], Alignment]) -> list[list[float]]:
            return [
                [alignment(score).angle for score in seed_scores] for seed_scores in scores.values()
            ]

        names = DirectCreditModel.create(
            next(iter(self.conditions.values())),
            observation_weight=1.0,
            streams=create_streams({"parameters": jr.key(0)}),
        ).parameter_names()
        return bar_chart(
            list(self.conditions),
            {
                "causal": ("Mean credit and causal gradient", angles(lambda s: s.causal)),
                "gain weighted": (
                    "Mean credit and gain-weighted gradient",
                    angles(lambda s: s.gain_weighted),
                ),
                "moment": ("Moment credit and causal gradient", angles(lambda s: s.moment)),
                "with shrinkage": (
                    "Moment and shrinkage credit and causal gradient",
                    angles(lambda s: s.with_shrinkage),
                ),
                "observational": (
                    "Observational credit and causal gradient",
                    angles(lambda s: s.observational),
                ),
            },
        ) | {
            "parameters": names,
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            },
        }


UNIT_GAIN = "Unit gain"
ENDOGENOUS_GAIN = "Endogenous gain"
DIRECT_CREDIT_SCENARIOS = {
    UNIT_GAIN: DirectCreditScenario(),
    ENDOGENOUS_GAIN: DirectCreditScenario(
        base_gain=0.5, gain_confounding=0.2, gain_noise_width=0.2
    ),
}


class DirectCreditExperiment(SeededExperiment):
    """Test 9: whether a controllable feature's credit follows the goal's causal gradient.

    The goal's confounded correlation with the feature opposes its causal effect, and the goal
    responds to the feature's value through its gain. Both conditions measure credit at the same
    operating point on held-out emissions. The unit-gain condition weights every emission equally.
    Under endogenous gain, the gain is 0.5 + 0.2 tanh(U) + γ̃, which depends on the confounder.
    Moment credit, which the emitter applies, is measured beside per-emission mean credit.
    """

    def __init__(
        self, solver: DirectCreditSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = DirectCreditSolver() if solver is None else solver
        super().__init__(
            name="sip-direct-credit",
            variants=[
                Variant(label=condition, solver=replace(solver, scenario=scenario))
                for condition, scenario in DIRECT_CREDIT_SCENARIOS.items()
            ],
            plotters=[
                DirectCreditPlotter(
                    name="direct-credit-angles",
                    title="Angles between expected credit and the causal gradients",
                    conditions=DIRECT_CREDIT_SCENARIOS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_direct_credit_experiment = DirectCreditExperiment()


class InheritedCreditConfiguration(DirectCreditConfiguration):
    """An inherited emission's direct-credit measurements, with its instrument and raw-goal credit.

    The instrument is the inherited instrument's mean, and the substrate is the predictor
    substrate's mean. The mean drift is the recorded mean cotangent, and raw-goal credit is the
    goal itself times that cotangent. Moment credit is the pulled-back gain times the goal moment
    that the goal moment map estimates from the substrate. The goal derivative is the goal's causal
    derivative with respect to the emitted value, at that value.
    """

    mean_drift: JaxRealArray  # (p,)
    raw_goal_credit: JaxRealArray  # (p,)
    goal_moment: JaxRealArray  # scalar
    goal_derivative: JaxRealArray  # scalar


class InheritedCreditModel(Model):
    """A non-controllable emitter whose only experiments come from its parent, at a fixed point.

    The observation map is affine in the observation content with weight 1, so the raw mean
    tracks the parent's value plus the confounder. Its bias makes the gain-weighted raw mean zero,
    where mean shrinkage would hold it. The gain-weighted instrument loss then centres the fitted
    instrument too, as the mean-credit argument assumes. The instrument map predicts the raw
    observation from the parent's instrument. A non-controllable emitter injects no noise, and a
    controllable one tops up its local variance to the desired variance. Training fits that
    first stage and the credit maps, and holds the observation map fixed. Each sample defines its
    own goal, so the model can keep training when the goal changes.
    """

    observation_map: GaussianNeuralProjection
    instrument_map: GaussianNeuralProjection
    desired_variance_map: GaussianNeuralProjection
    goal_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection
    controllable: bool = eqx.field(static=True, default=False)

    @classmethod
    def create(
        cls,
        scenario: InheritedCreditScenario,
        *,
        controllable: bool = False,
        streams: Mapping[str, RngStream],
    ) -> InheritedCreditModel:
        def projection(out_features: int = 1) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=1, out_features=out_features, streams=streams
            )

        observation_map = with_output_weight(projection(), 1.0)
        centre = NormalPP(
            jnp.full(1, scenario.gain_weighted_content_mean()),
            jnp.full(1, 1.0 / FEATURE_OBSERVATION_VARIANCE),
        ).to_nat()
        # The raw mean is affine in the content's mean, so this bias centres it under gain
        # weighting.
        observation_map = eqx.tree_at(
            lambda p: p.layers[0].bias.value,
            observation_map,
            observation_map.layers[0].bias.value - observation_map.infer(centre).mean(),
        )
        return InheritedCreditModel(
            observation_map=observation_map,
            instrument_map=projection(),
            desired_variance_map=projection(),
            goal_baseline_map=projection(),
            goal_moment_map=projection(out_features=3),
            controllable=controllable,
        )

    def emitter(self) -> Emitter:
        """Assemble the emitter from the maps."""
        credit = Credit.from_maps(self.goal_baseline_map, self.goal_moment_map)
        return Emitter.from_maps(
            observation_map=self.observation_map,
            instrument_map=self.instrument_map,
            desired_variance_map=self.desired_variance_map,
            credit=credit,
            controllable=self.controllable,
        )

    @override
    def infer(
        self,
        observation: object,
        state: object,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> ModelResult:
        """Measure the emission's credit and fit the first stage and credit maps.

        See `_measure_credit`. The loss sums the instrument loss and the credit maps' losses.
        """
        assert isinstance(observation, InheritedCreditState)
        measurement = _measure_credit(
            self.emitter(),
            streams["inference"].key(),
            content=observation.content,
            predictor=observation.predictor,
            gain_observation=observation.gain,
            goal_of=observation.sample.goal,
        )
        configuration = InheritedCreditConfiguration(
            gain=measurement.gain,
            value=measurement.value,
            goal=measurement.goal,
            goal_residual=measurement.goal_residual,
            mean_credit=measurement.mean_credit,
            shrinkage_credit=measurement.shrinkage_credit,
            observational_credit=measurement.observational_credit,
            mean_jacobian=measurement.mean_jacobian,
            instrument=measurement.instrument,
            substrate=measurement.substrate,
            mean_drift=measurement.mean_drift,
            raw_goal_credit=measurement.raw_goal_credit,
            goal_moment=measurement.goal_moment,
            moment_credit=measurement.moment_credit,
            quadratic_moment=measurement.quadratic_moment,
            quadratic_experiment=measurement.quadratic_experiment,
            local_variance=measurement.local_variance,
            goal_derivative=observation.sample.goal_derivative(measurement.value),
        )
        return ModelResult(
            loss=measurement.credit_map_loss + measurement.instrument_loss,
            configurations=frozendict({_FEATURE_NODE: configuration}),
            state=state,
        )

    def parameter_names(self) -> list[str]:
        """Return the observation map's trainable parameter names in flattened order."""
        return _parameter_names(self.emitter())


class InheritedCreditTelemetry(Telemetry):
    """Record every held-out inherited emission's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> InheritedCreditConfiguration:
        configuration = inference_result.model_configuration[_FEATURE_NODE]
        assert isinstance(configuration, InheritedCreditConfiguration)
        return configuration


def _slope(response: np.ndarray, regressor: np.ndarray) -> float:
    """Return the least-squares slope of the response on the regressor, with an intercept."""
    return float(np.cov(response, regressor)[0, 1] / np.var(regressor, ddof=1))


@dataclass(frozen=True)
class InheritedCreditScores:
    """One run's fitted maps, expected credit vectors, oracle gradients, and their alignments.

    Each expectation is a mean over the run's held-out emissions. The target gradient is the
    causal gradient E[G'(x) ∂μ/∂θ], where G'(x) is the goal's causal derivative at the emitted
    value x. The goal responds to x through the gain, so G'(x) already carries the gain once. The
    gain-weighted gradient E[γ G'(x) ∂μ/∂θ], which counts the gain twice, is recorded for
    comparison; it equals the target under unit gain. Three forms
    of credit scale the same recorded mean cotangent: raw-goal credit uses the goal itself,
    constant-baseline credit subtracts the held-out mean goal, and mean credit subtracts the
    fitted goal baseline, which reads the substrate. Moment credit instead pulls back the gain
    times the fitted goal moment.

    Three diagnostics check the fitted maps. The first-stage slope regresses the emitted value on
    the instrument, which an exact first stage puts at one. The instrument mean should be near
    zero, as should the baseline slope, which regresses the goal residual on the substrate. The
    confounded slope regresses the goal on the value. The goal moment is the mean fitted moment
    per unit of gain.

    The upper alignments score mean and moment credit where the context, which the substrate
    reveals, is nonnegative. Each is the inner product of that region's share of the credit with
    its share of the target gradient, divided by the norms of the whole credit and of that share
    of the gradient. It is zero where credit makes no update and negative where credit descends
    the goal.
    """

    confounded_slope: float
    first_stage_slope: float
    instrument_mean: float
    baseline_slope: float
    mean_residual: float
    goal_moment: float
    mean_credit: list[float]
    moment_credit: list[float]
    raw_goal_credit: list[float]
    constant_baseline_credit: list[float]
    shrinkage_credit: list[float]
    observational_credit: list[float]
    causal_gradient: list[float]
    gain_weighted_gradient: list[float]
    target: Alignment  # mean credit and the causal gradient
    raw_goal: Alignment  # raw-goal credit and the causal gradient
    constant_baseline: Alignment  # constant-baseline credit and the causal gradient
    moment: Alignment  # moment credit and the causal gradient
    gain_weighted: Alignment  # mean credit and the gain-weighted gradient
    with_shrinkage: Alignment  # mean and shrinkage credit and the causal gradient
    observational: Alignment  # observational credit and the causal gradient
    upper_mean: float
    upper_moment: float


def score_inherited_credit_run(run: Run) -> InheritedCreditScores:
    samples = run.inference_results.telemetries[InheritedCreditTelemetry()]
    assert isinstance(samples, InheritedCreditConfiguration)

    def scalars(values: JaxRealArray) -> np.ndarray:
        return np.asarray(values).ravel()

    def mean_vector(values: JaxRealArray) -> np.ndarray:
        array = np.asarray(values)
        return array.reshape(-1, array.shape[-1]).mean(axis=0)

    gain, value, goal = scalars(samples.gain), scalars(samples.value), scalars(samples.goal)
    instrument, residual = scalars(samples.instrument), scalars(samples.goal_residual)
    jacobian = np.asarray(samples.mean_jacobian).reshape(gain.size, -1)
    derivative = scalars(samples.goal_derivative)[:, np.newaxis]
    upper = scalars(samples.substrate)[:, np.newaxis] >= 0.0
    mean_credit = mean_vector(samples.mean_credit)
    moment_credit = mean_vector(samples.moment_credit)
    raw_goal_credit = mean_vector(samples.raw_goal_credit)
    constant_baseline_credit = raw_goal_credit - goal.mean() * mean_vector(samples.mean_drift)
    shrinkage_credit = mean_vector(samples.shrinkage_credit)
    observational_credit = mean_vector(samples.observational_credit)
    target_samples = derivative * jacobian
    causal_gradient = target_samples.mean(axis=0)
    gain_weighted_gradient = (gain[:, np.newaxis] * target_samples).mean(axis=0)
    upper_target = (upper * target_samples).mean(axis=0)

    def upper_alignment(credit_samples: JaxRealArray, credit: np.ndarray) -> float:
        upper_credit = (upper * np.asarray(credit_samples).reshape(gain.size, -1)).mean(axis=0)
        return float(
            upper_credit @ upper_target / (np.linalg.norm(credit) * np.linalg.norm(upper_target))
        )

    return InheritedCreditScores(
        confounded_slope=_slope(goal, value),
        first_stage_slope=_slope(value, instrument),
        instrument_mean=float(instrument.mean()),
        baseline_slope=_slope(residual, scalars(samples.substrate)),
        mean_residual=float(residual.mean()),
        goal_moment=float(scalars(samples.goal_moment).mean()),
        mean_credit=mean_credit.tolist(),
        moment_credit=moment_credit.tolist(),
        raw_goal_credit=raw_goal_credit.tolist(),
        constant_baseline_credit=constant_baseline_credit.tolist(),
        shrinkage_credit=shrinkage_credit.tolist(),
        observational_credit=observational_credit.tolist(),
        causal_gradient=causal_gradient.tolist(),
        gain_weighted_gradient=gain_weighted_gradient.tolist(),
        target=Alignment.between(mean_credit, causal_gradient),
        raw_goal=Alignment.between(raw_goal_credit, causal_gradient),
        constant_baseline=Alignment.between(constant_baseline_credit, causal_gradient),
        moment=Alignment.between(moment_credit, causal_gradient),
        gain_weighted=Alignment.between(mean_credit, gain_weighted_gradient),
        with_shrinkage=Alignment.between(mean_credit + shrinkage_credit, causal_gradient),
        observational=Alignment.between(observational_credit, causal_gradient),
        upper_mean=upper_alignment(samples.mean_credit, mean_credit),
        upper_moment=upper_alignment(samples.moment_credit, moment_credit),
    )


class InheritedCreditSolver(Solver[InheritedCreditProblem]):
    """Fit an inherited emitter's first stage and credit maps, then measure its credit.

    Training batches fit the instrument map and the credit maps at the fixed operating point.
    Measurement then holds them fixed.
    """

    _: KW_ONLY
    scenario: InheritedCreditScenario = eqx.field(default_factory=InheritedCreditScenario)
    controllable: bool = eqx.field(static=True, default=False)
    training_examples: int = int_field(default=8192, domain=IntDistribution(1, 1 << 14, log=True))
    learning_rate: float = float_field(
        default=0.001, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    inference_examples: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))
    inference_batch_size: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))

    @override
    def problem(self) -> InheritedCreditProblem:
        return InheritedCreditProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        return InheritedCreditModel.create(
            self.scenario, controllable=self.controllable, streams=streams
        )


class InheritedCreditPlotter(Plotter):
    """Compare each condition's expected credit with its target gradient.

    The bars show the angle between each expected update and a gradient. The seed scores record
    the fitted maps' diagnostics, the inner products, and the vectors, labelled by the parameter
    names.
    """

    _: KW_ONLY
    conditions: Mapping[str, InheritedCreditScenario] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((InheritedCreditTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [score_inherited_credit_run(run) for run in seed_runs(runs, condition)]
            for condition in self.conditions
        }

        def angles(alignment: Callable[[InheritedCreditScores], Alignment]) -> list[list[float]]:
            return [
                [alignment(score).angle for score in seed_scores] for seed_scores in scores.values()
            ]

        names = InheritedCreditModel.create(
            next(iter(self.conditions.values())),
            streams=create_streams({"parameters": jr.key(0)}),
        ).parameter_names()
        return bar_chart(
            list(self.conditions),
            {
                "target": ("Mean credit and target gradient", angles(lambda s: s.target)),
                "raw goal": ("Raw-goal credit and target gradient", angles(lambda s: s.raw_goal)),
                "constant baseline": (
                    "Constant-baseline credit and target gradient",
                    angles(lambda s: s.constant_baseline),
                ),
                "moment": ("Moment credit and target gradient", angles(lambda s: s.moment)),
                "observational": (
                    "Observational credit and causal gradient",
                    angles(lambda s: s.observational),
                ),
            },
        ) | {
            "parameters": names,
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            },
        }


CONFOUNDED_GAIN = "Confounded gain"
CONTEXT_GAIN = "Context gain"
EXOGENOUS_GAIN = "Exogenous gain"
_GOAL_OFFSET = 2.0
INHERITED_CREDIT_SCENARIOS = {
    UNIT_GAIN: InheritedCreditScenario(goal_offset=_GOAL_OFFSET),
    CONFOUNDED_GAIN: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET, base_gain=0.5, gain_confounding=0.2, gain_noise_width=0.2
    ),
    CONTEXT_GAIN: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET,
        base_gain=0.5,
        gain_confounding=0.2,
        gain_noise_width=0.2,
        gain_reads_context=True,
    ),
    EXOGENOUS_GAIN: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET, base_gain=0.5, gain_noise_width=0.4
    ),
}


class InheritedCreditExperiment(SeededExperiment):
    """Test 10: whether an inherited feature's mean credit follows the goal's causal gradient.

    This is test 10's first command, `sip-inherited-credit`; `sip-inherited-credit-limits` is
    its second.

    The feature's only experiments come from its parent, so the draw changes both the instrument
    and the observation map's parameter derivative. Every condition adds 2 to the goal and
    measures credit on held-out emissions, with the confounder hidden from the substrate:
    - unit gain;
    - gain 0.5 + 0.2 tanh(V) + γ̃, which depends on the hidden confounder V;
    - gain 0.5 + 0.2 tanh(C) + γ̃, which depends on the context C that the substrate reveals;
    - gain 0.5 + γ̃ with γ̃ uniform on [-0.4, 0.4], which depends on neither.

    Moment credit, which pulls back the gain times the fitted goal moment, is measured alongside.
    """

    def __init__(
        self, solver: InheritedCreditSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = InheritedCreditSolver() if solver is None else solver
        super().__init__(
            name="sip-inherited-credit",
            variants=[
                Variant(label=condition, solver=replace(solver, scenario=scenario))
                for condition, scenario in INHERITED_CREDIT_SCENARIOS.items()
            ],
            plotters=[
                InheritedCreditPlotter(
                    name="inherited-credit-angles",
                    title="Angles between expected inherited credit and the causal gradients",
                    conditions=INHERITED_CREDIT_SCENARIOS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_inherited_credit_experiment = InheritedCreditExperiment()


class InheritedCreditLimitsPlotter(Plotter):
    """Compare each condition's mean and moment credit with its target gradient.

    The bars show the angle between each expected update and the target gradient. The seed scores
    record every inherited-credit score, including the upper-region alignments.
    """

    _: KW_ONLY
    conditions: Sequence[str] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((InheritedCreditTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [score_inherited_credit_run(run) for run in seed_runs(runs, condition)]
            for condition in self.conditions
        }

        def angles(alignment: Callable[[InheritedCreditScores], Alignment]) -> list[list[float]]:
            return [
                [alignment(score).angle for score in seed_scores] for seed_scores in scores.values()
            ]

        return bar_chart(
            list(self.conditions),
            {
                "target": ("Mean credit", angles(lambda s: s.target)),
                "moment": ("Moment credit", angles(lambda s: s.moment)),
            },
        ) | {
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            }
        }


CURVED_GOAL = "Curved goal"
WEAK_EXPERIMENTS = "Weak experiments"
UNEXPERIMENTED_REGION = "Unexperimented region"
INHERITED_CREDIT_LIMIT_SCENARIOS = {
    CURVED_GOAL: InheritedCreditScenario(goal_offset=_GOAL_OFFSET, goal_curvature=0.5),
    WEAK_EXPERIMENTS: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET, upper_causal_effect=-1.0, upper_noise_scale=0.1
    ),
    UNEXPERIMENTED_REGION: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET, upper_causal_effect=-1.0, upper_noise_scale=0.0
    ),
}


class InheritedCreditLimitsExperiment(SeededExperiment):
    """Test 10, limits: where moment credit is weaker than per-emission mean credit.

    This is test 10's second command, `sip-inherited-credit-limits`. It asks whether moment
    credit keeps following the target gradient where a learned map may fail.

    Each condition uses the inherited setup of test 10 with unit gain and a goal offset of 2:
    - a curved goal, G'(x) = 1 + x / 2, whose slope varies with the hidden part of the value;
    - a goal whose slope is 1 for negative context and -1 for nonnegative context, where the
      parent's noise shrinks to a tenth;
    - the same goal with no noise at all for nonnegative context.
    """

    def __init__(
        self, solver: InheritedCreditSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = InheritedCreditSolver() if solver is None else solver
        super().__init__(
            name="sip-inherited-credit-limits",
            variants=[
                Variant(label=condition, solver=replace(solver, scenario=scenario))
                for condition, scenario in INHERITED_CREDIT_LIMIT_SCENARIOS.items()
            ],
            plotters=[
                InheritedCreditLimitsPlotter(
                    name="inherited-credit-limit-angles",
                    title="Angles between expected mean and moment credit and the target gradient",
                    conditions=tuple(INHERITED_CREDIT_LIMIT_SCENARIOS),
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_inherited_credit_limits_experiment = InheritedCreditLimitsExperiment()


class PrecisionCreditTelemetry(Telemetry):
    """Record every held-out emission's configuration, from either credit setup."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> DirectCreditConfiguration:
        configuration = inference_result.model_configuration[_FEATURE_NODE]
        assert isinstance(configuration, DirectCreditConfiguration)
        return configuration


def _precision_fixed_point(numerator: np.ndarray, denominator: np.ndarray) -> float:
    """Return where the affine update E[-(numerator + κ denominator) / 2] vanishes, floored at zero.

    Precision is positive, so an update that is negative for every positive precision drives it to
    zero.
    """
    return max(0.0, float(-numerator.mean() / denominator.mean()))


@dataclass(frozen=True)
class PrecisionCreditScores:
    """One run's precision fixed points and the diagnostics of the quadratic goal moment.

    Precision credit's expected cotangent on the raw precision κ is E[-γ (q + κ c² / 2) / 2], where
    q is the fitted quadratic goal moment per unit of gain and c the quadratic experiment, and
    precision shrinkage adds E[-ρ γ (κ - κ₀)]. Their sum is affine in κ, and its zero, floored at
    zero, is the precision that the circuit settles at: a weighted average of the fitted curvature
    and the prior κ₀. The
    per-emission rule that it replaced scales the quadratic contribution γ ι² by the quadratic goal
    residual, the goal residual plus the centred cost κ γ ι² / 2; its fixed point uses the cost's
    mean given the substrate, fitted here by a cubic regression on the substrate.

    The lower and upper fixed points restrict moment credit to emissions whose substrate is
    negative or nonnegative. The miscentring is the mean quadratic experiment, and the shrinkage
    is Var(c) / E[c²], the factor by which miscentring scales the fixed point. The predicted
    moment is -k Var(c) / 2 for the goal's curvature k. The first-stage slope b regresses the
    emitted value on the instrument, so the goal's curvature in the instrument's units is k b².
    The calibrated fixed point replaces the fitted moment by -k b² c² / 2, the moment of a goal
    with exactly that curvature, so it is the curvature biased toward the prior by shrinkage alone.
    The local noise fraction is the fraction of emissions whose local draw has positive variance.
    """

    curvature: float
    fixed_point: float
    per_emission_fixed_point: float
    lower_fixed_point: float
    upper_fixed_point: float
    miscentring: float
    shrinkage: float
    quadratic_moment: float
    predicted_quadratic_moment: float
    first_stage_slope: float
    calibrated_fixed_point: float
    local_noise_fraction: float


def score_precision_credit_run(run: Run, curvature: float) -> PrecisionCreditScores:
    samples = run.inference_results.telemetries[PrecisionCreditTelemetry()]
    assert isinstance(samples, DirectCreditConfiguration)

    def scalars(values: JaxRealArray) -> np.ndarray:
        return np.asarray(values).ravel()

    gain, value = scalars(samples.gain), scalars(samples.value)
    instrument, residual = scalars(samples.instrument), scalars(samples.goal_residual)
    moment, experiment = scalars(samples.quadratic_moment), scalars(samples.quadratic_experiment)
    substrate = scalars(samples.substrate)
    upper = substrate >= 0.0
    # Precision credit plus precision shrinkage is affine in κ: -(numerator + κ denominator) / 2.
    numerator = gain * moment - 2.0 * PRECISION_SHRINKAGE * PRIOR_PRECISION * gain
    denominator = 0.5 * gain * np.square(experiment) + 2.0 * PRECISION_SHRINKAGE * gain
    contribution = gain * np.square(instrument)
    features = np.vander(substrate, 4)
    coefficients, *_ = np.linalg.lstsq(features, contribution, rcond=None)
    centred_contribution = contribution - features @ coefficients
    variance = float(np.var(experiment))
    second_moment = float(np.mean(np.square(experiment)))
    slope = _slope(value, instrument)
    calibrated_moment = -0.5 * curvature * slope**2 * np.square(experiment)
    return PrecisionCreditScores(
        curvature=curvature,
        fixed_point=_precision_fixed_point(numerator, denominator),
        per_emission_fixed_point=_precision_fixed_point(
            contribution * residual, 0.5 * contribution * centred_contribution
        ),
        lower_fixed_point=_precision_fixed_point(numerator[~upper], denominator[~upper])
        if np.any(~upper)
        else math.nan,
        upper_fixed_point=_precision_fixed_point(numerator[upper], denominator[upper])
        if np.any(upper)
        else math.nan,
        miscentring=float(np.mean(experiment)),
        shrinkage=variance / second_moment if second_moment > 0.0 else math.nan,
        quadratic_moment=float(np.mean(moment)),
        predicted_quadratic_moment=-0.5 * curvature * variance,
        first_stage_slope=slope,
        calibrated_fixed_point=_precision_fixed_point(
            numerator - gain * moment + gain * calibrated_moment, denominator
        ),
        local_noise_fraction=float(np.mean(scalars(samples.local_variance) > 0.0)),
    )


class PrecisionCreditPlotter(Plotter):
    """Compare each condition's precision fixed points with the goal's curvature.

    The bars show the fixed points of precision credit and of the per-emission rule. The seed
    scores record every precision score.
    """

    _: KW_ONLY
    curvatures: Mapping[str, float] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((PrecisionCreditTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_precision_credit_run(run, curvature) for run in seed_runs(runs, condition)
            ]
            for condition, curvature in self.curvatures.items()
        }

        charted = list(scores)

        def values(attribute: str) -> list[list[float]]:
            return [
                [getattr(score, attribute) for score in scores[condition]] for condition in charted
            ]

        return bar_chart(
            charted,
            {
                "precision": ("Precision credit", values("fixed_point")),
                "per emission": (
                    "Per-emission precision credit",
                    values("per_emission_fixed_point"),
                ),
                "curvature": ("Goal curvature", values("curvature")),
            },
        ) | {
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            }
        }


CURVATURE = "Curvature 1"
SHALLOW_CURVATURE = "Curvature 0.25"
UPWARD_CURVATURE = "Upward curvature"
VARYING_GAIN = "Varying gain"
CONFOUNDED_CURVATURE = "Confounded gain"
CONFOUNDED_UPWARD = "Confounded gain, upward"
INHERITED_CURVATURE = "Inherited"
UNEXPERIMENTED_CURVATURE = "Unexperimented region"
_CONFOUNDED_GAIN = {"base_gain": 0.5, "gain_confounding": 0.2, "gain_noise_width": 0.2}
PRECISION_CREDIT_SCENARIOS: Mapping[str, DirectCreditScenario | InheritedCreditScenario] = {
    CURVATURE: DirectCreditScenario(goal_curvature=-1.0),
    SHALLOW_CURVATURE: DirectCreditScenario(goal_curvature=-0.25),
    UPWARD_CURVATURE: DirectCreditScenario(goal_curvature=0.5),
    VARYING_GAIN: DirectCreditScenario(goal_curvature=-1.0, base_gain=0.5, gain_noise_width=0.4),
    CONFOUNDED_CURVATURE: DirectCreditScenario(goal_curvature=-1.0, **_CONFOUNDED_GAIN),
    CONFOUNDED_UPWARD: DirectCreditScenario(goal_curvature=0.5, **_CONFOUNDED_GAIN),
    INHERITED_CURVATURE: InheritedCreditScenario(goal_offset=_GOAL_OFFSET, goal_curvature=-1.0),
    UNEXPERIMENTED_CURVATURE: InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET, goal_curvature=-1.0, upper_noise_scale=0.0
    ),
}


class PrecisionCreditExperiment(SeededExperiment):
    """Test 11: whether precision credit settles the raw precision at the goal's curvature.

    Controllable conditions use the operating point of test 9 and inherited ones that of test 10,
    each with a goal whose downward curvature per unit of gain is known:
    - curvature 1 and 0.25 under unit gain;
    - a goal that curves upward, where precision should go to zero;
    - a gain that varies independently of everything else;
    - a gain that reads the confounder, which the substrate cannot see, with the goal curving
      down or up;
    - a non-controllable feature whose experiments come from its parent;
    - the same feature with no experiments where the context is nonnegative.
    """

    def __init__(
        self,
        direct_solver: DirectCreditSolver | None = None,
        inherited_solver: InheritedCreditSolver | None = None,
        *,
        seeds: int = SEED_COUNT,
    ) -> None:
        direct = DirectCreditSolver() if direct_solver is None else direct_solver
        inherited = InheritedCreditSolver() if inherited_solver is None else inherited_solver

        def solver(scenario: DirectCreditScenario | InheritedCreditScenario) -> Solver[Any]:
            if isinstance(scenario, DirectCreditScenario):
                return replace(direct, scenario=scenario)
            return replace(inherited, scenario=scenario)

        super().__init__(
            name="sip-precision-credit",
            variants=[
                Variant(label=condition, solver=solver(scenario))
                for condition, scenario in PRECISION_CREDIT_SCENARIOS.items()
            ],
            plotters=[
                PrecisionCreditPlotter(
                    name="precision-credit-fixed-points",
                    title="Precision fixed points against the goal's curvature",
                    curvatures={
                        condition: -scenario.goal_curvature
                        for condition, scenario in PRECISION_CREDIT_SCENARIOS.items()
                    },
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_precision_credit_experiment = PrecisionCreditExperiment()


class SharedParameterConfiguration(NodeConfiguration):
    """One episode's emissions and goal, and the observation map's mean Jacobian at each step.

    Every field but the goal has a leading step axis. The goal residual is the goal less the goal
    baseline fitted at that step's substrate. The linear experiment is the noised instrument's mean
    times its precision, before gain. The moment contribution is moment credit's raw-mean
    cotangent, the gain times the linear goal moment. The Jacobian is the derivative of the step's
    raw mean with respect to the observation map's parameters, flattened in leaf order. A pullback
    is linear in its cotangent, so a raw-mean cotangent pulls back to that cotangent times the
    Jacobian.
    """

    gain: JaxRealArray  # (steps,)
    value: JaxRealArray  # (steps,)
    goal: JaxRealArray  # scalar
    goal_residual: JaxRealArray  # (steps,)
    linear_experiment: JaxRealArray  # (steps,)
    moment_contribution: JaxRealArray  # (steps,)
    mean_jacobian: JaxRealArray  # (steps, p)


class SharedParameterModel(Model):
    """A controllable emitter that emits at every step of an episode from one observation map.

    The observation map is affine in the observation content, with zero weight and zero bias, so
    every raw mean is zero and mean shrinkage vanishes. The instrument and desired variance maps
    are those of `DirectCreditModel`, so each emission injects unit-variance noise with a centred,
    unit-precision instrument. The goal arrives after the episode's last emission, and the model
    credits it to each emission, as the lag filter would if the goal held until each emission's
    next step. Its loss holds the observation and instrument maps fixed, so training fits only the
    credit maps.
    """

    observation_map: GaussianNeuralProjection
    instrument_map: GaussianNeuralProjection
    desired_variance_map: GaussianNeuralProjection
    goal_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection
    scenario: SharedParameterScenario = eqx.field(static=True)

    @classmethod
    def create(
        cls, scenario: SharedParameterScenario, *, streams: Mapping[str, RngStream]
    ) -> SharedParameterModel:
        def projection(out_features: int = 1) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=1, out_features=out_features, streams=streams
            )

        observation_map = with_output_weight(projection(), 0.0)
        observation_map = eqx.tree_at(
            lambda p: p.layers[0].bias.value,
            observation_map,
            jnp.zeros_like(observation_map.layers[0].bias.value),
        )
        return SharedParameterModel(
            observation_map=observation_map,
            instrument_map=with_output_weight(projection(), 0.0),
            desired_variance_map=with_output_weight(projection(), 0.0),
            goal_baseline_map=projection(),
            goal_moment_map=projection(out_features=3),
            scenario=scenario,
        )

    def emitter(self) -> Emitter:
        """Assemble a controllable emitter from the maps."""
        credit = Credit.from_maps(self.goal_baseline_map, self.goal_moment_map)
        return Emitter.from_maps(
            observation_map=self.observation_map,
            instrument_map=self.instrument_map,
            desired_variance_map=self.desired_variance_map,
            credit=credit,
            controllable=True,
        )

    @override
    def infer(
        self,
        observation: object,
        state: object,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> ModelResult:
        """Emit at each step, credit the episode's goal to every emission, and fit the credit maps.

        The loss sums each emission's credit map losses: the goal baseline and goal moment fits
        and the total variance fit.
        """
        assert isinstance(observation, SharedParameterState)
        emitter = self.emitter()
        keys = jr.split(streams["inference"].key(), self.scenario.steps)
        emissions = []
        jacobians = []
        for step, key in enumerate(keys):
            content, predictor, gain = tree.map(
                lambda leaf, step=step: leaf[step],
                (observation.content, observation.predictor, observation.gain),
            )
            emissions.append(
                emitter.emit(
                    key, observation_content=content, predictor=predictor, gain_observation=gain
                )
            )
            _, pullback = emitter.observation_projection.infer(content)
            (parameters,) = pullback(
                ObservationCoordinates(mean=jnp.ones(1), precision=jnp.zeros(1))
            )
            jacobians.append(_flatten(parameters))
        values = jnp.stack([emission.message.observation.mean()[0] for emission in emissions])
        goal = self.scenario.goal(values)
        outputs = [
            _credit_goal(emitter.credit, emission.credit_emission, goal) for emission in emissions
        ]
        retained = [emission.credit_emission.retained for emission in emissions]
        configuration = SharedParameterConfiguration(
            gain=jnp.stack([record.gain[0] for record in retained]),
            value=values,
            goal=goal,
            goal_residual=jnp.stack([output.baseline_goal_residual for output in outputs]),
            linear_experiment=jnp.stack([record.linear_experiment[0] for record in retained]),
            moment_contribution=jnp.stack(
                [emission.credit_emission.moment_contribution[0] for emission in emissions]
            ),
            mean_jacobian=jnp.stack(jacobians),
        )
        loss = sum(
            (
                output.loss + emission.credit_emission.total_variance_loss
                for output, emission in zip(outputs, emissions, strict=True)
            ),
            start=jnp.zeros(()),
        )
        return ModelResult(
            loss=loss,
            configurations=frozendict({_FEATURE_NODE: configuration}),
            state=state,
        )

    def parameter_names(self) -> list[str]:
        """Return the observation map's trainable parameter names in flattened order."""
        return _parameter_names(self.emitter())


class SharedParameterTelemetry(Telemetry):
    """Record every held-out episode's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> SharedParameterConfiguration:
        configuration = inference_result.model_configuration[_FEATURE_NODE]
        assert isinstance(configuration, SharedParameterConfiguration)
        return configuration


@dataclass(frozen=True)
class SharedParameterScores:
    """One run's expected updates to the observation map's parameters, step by step.

    Each expectation is a mean over the run's held-out episodes, and each vector lists the
    observation map's parameters in leaf order. For step t, let J_t be the raw mean's Jacobian, γ_t
    the gain, e_t the linear experiment, and r_t the goal residual. Then:
    - the causal gradient is the derivative of the expected goal, Σ_t w_t E[J_t] for the goal's
      weight w_t on step t's value;
    - moment credit is E[m_t J_t] at each step, where m_t is moment credit's raw-mean cotangent,
      which the emitter pulls back through that step's map;
    - retained credit is E[r_t γ_t e_t J_t] at each step, the per-emission rule with each step's
      own pullback retained until the goal arrives;
    - final-pullback credit is E[(Σ_t r_t γ_t e_t) J_T], the rule that sums the steps' raw-mean
      cotangents and pulls the sum back through the last step's map only.

    The goal moments are the mean of m_t / γ_t at each step.
    """

    goal_moments: list[float]
    causal_gradient: list[float]
    moment_credit: list[list[float]]
    retained_credit: list[list[float]]
    final_pullback_credit: list[float]

    @property
    def moment_credit_sum(self) -> list[float]:
        return np.sum(self.moment_credit, axis=0).tolist()

    @property
    def retained_credit_sum(self) -> list[float]:
        return np.sum(self.retained_credit, axis=0).tolist()


def score_shared_parameter_run(
    run: Run, scenario: SharedParameterScenario
) -> SharedParameterScores:
    samples = run.inference_results.telemetries[SharedParameterTelemetry()]
    assert isinstance(samples, SharedParameterConfiguration)

    def per_step(values: JaxRealArray) -> np.ndarray:
        """Return the values with one row per episode and one column per step."""
        return np.asarray(values).reshape(-1, scenario.steps)

    gain = per_step(samples.gain)
    jacobian = np.asarray(samples.mean_jacobian)
    jacobian = jacobian.reshape(-1, scenario.steps, jacobian.shape[-1])
    moment = per_step(samples.moment_contribution)
    retained = per_step(samples.goal_residual) * gain * per_step(samples.linear_experiment)
    weights = np.asarray(scenario.goal_weights)
    return SharedParameterScores(
        goal_moments=(moment / gain).mean(axis=0).tolist(),
        causal_gradient=(weights @ jacobian.mean(axis=0)).tolist(),
        moment_credit=(moment[..., np.newaxis] * jacobian).mean(axis=0).tolist(),
        retained_credit=(retained[..., np.newaxis] * jacobian).mean(axis=0).tolist(),
        final_pullback_credit=(retained.sum(axis=1)[:, np.newaxis] * jacobian[:, -1])
        .mean(axis=0)
        .tolist(),
    )


class SharedParameterSolver(Solver[SharedParameterProblem]):
    """Fit an emitter's credit maps, then measure its credit on held-out episodes.

    Training batches fit only the credit maps, at the fixed operating point. Measurement then holds
    them fixed.
    """

    _: KW_ONLY
    scenario: SharedParameterScenario = eqx.field(default_factory=SharedParameterScenario)
    training_examples: int = int_field(default=512, domain=IntDistribution(1, 1 << 12, log=True))
    learning_rate: float = float_field(
        default=0.01, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    inference_examples: int = int_field(default=1024, domain=IntDistribution(1, 1 << 14, log=True))
    inference_batch_size: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))

    @override
    def problem(self) -> SharedParameterProblem:
        return SharedParameterProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        return SharedParameterModel.create(self.scenario, streams=streams)


SHARED_WEIGHT = "layers[0].weight"


class SharedParameterPlotter(Plotter):
    """Compare each rule's expected update to the shared weight with the causal gradient.

    The bars show the shared weight's component of each update. The seed scores record every
    parameter's component, labelled by the parameter names.
    """

    _: KW_ONLY
    conditions: Mapping[str, SharedParameterScenario] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((SharedParameterTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_shared_parameter_run(run, scenario) for run in seed_runs(runs, condition)
            ]
            for condition, scenario in self.conditions.items()
        }
        names = SharedParameterModel.create(
            next(iter(self.conditions.values())),
            streams=create_streams({"parameters": jr.key(0)}),
        ).parameter_names()
        index = names.index(SHARED_WEIGHT)

        def weights(update: Callable[[SharedParameterScores], list[float]]) -> list[list[float]]:
            return [
                [update(score)[index] for score in seed_scores] for seed_scores in scores.values()
            ]

        steps = next(iter(self.conditions.values())).steps
        return bar_chart(
            list(self.conditions),
            {
                "causal": ("Causal gradient", weights(lambda s: s.causal_gradient)),
                **{
                    f"moment step {step}": (
                        f"Moment credit at step {step}",
                        weights(lambda s, step=step: s.moment_credit[step]),
                    )
                    for step in range(steps)
                },
                "moment": ("Moment credit", weights(lambda s: s.moment_credit_sum)),
                "retained": (
                    "Per-emission credit with each step's pullback",
                    weights(lambda s: s.retained_credit_sum),
                ),
                "final pullback": (
                    "Summed credit with the final pullback",
                    weights(lambda s: s.final_pullback_credit),
                ),
            },
        ) | {
            "parameters": names,
            "seed scores": {
                condition: [
                    asdict(score)
                    | {
                        "moment_credit_sum": score.moment_credit_sum,
                        "retained_credit_sum": score.retained_credit_sum,
                    }
                    for score in seed_scores
                ]
                for condition, seed_scores in scores.items()
            },
        }


STEP_IN_SUBSTRATE = "Step in substrate"
STEP_HIDDEN = "Step hidden from substrate"
SHARED_PARAMETER_SCENARIOS = {
    STEP_IN_SUBSTRATE: SharedParameterScenario(),
    STEP_HIDDEN: SharedParameterScenario(step_in_substrate=False),
}


class SharedParameterExperiment(SeededExperiment):
    """Test 12: whether credit recovers the full effect of a weight that two steps share.

    The episode emits x₀ = θ + x̃₀ and then x₁ = -θ + x̃₁ from one observation map, and the goal
    2 x₀ + x₁ credits both emissions, so the causal gradient on θ is 2 - 1 = 1. Each condition
    reports the update from each step and their sum, under moment credit, which the emitter
    applies at emission, and under two per-emission rules: one that retains each step's pullback,
    and the older one that sums the steps' contributions and pulls them back through the final
    step's map. When the substrate reveals the step, the goal moment map can fit each step's
    moment. When it does not, the map can fit only their average.
    """

    def __init__(
        self, solver: SharedParameterSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = SharedParameterSolver() if solver is None else solver
        super().__init__(
            name="sip-shared-parameter-credit",
            variants=[
                Variant(label=condition, solver=replace(solver, scenario=scenario))
                for condition, scenario in SHARED_PARAMETER_SCENARIOS.items()
            ],
            plotters=[
                SharedParameterPlotter(
                    name="shared-parameter-credit",
                    title="Expected updates to a weight that two steps share",
                    conditions=SHARED_PARAMETER_SCENARIOS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_shared_parameter_credit_experiment = SharedParameterExperiment()


CONTROLLABLE_CURVATURE = "Curvature 1"
CONTROLLABLE_SHALLOW_CURVATURE = "Curvature 0.25"


def _inherited_only(goal_curvature: float) -> InheritedCreditScenario:
    """Return an inherited scenario at a fixed substrate whose parent's noise avoids zero.

    The parent's noise is at least 1.5 in magnitude, so every squared inherited displacement
    exceeds the child's desired variance, about one, and the child adds no noise of its own.
    """
    return InheritedCreditScenario(
        goal_offset=_GOAL_OFFSET,
        goal_curvature=goal_curvature,
        context_scale=0.0,
        noise_floor=1.5,
    )


INHERITED_PRECISION_SCENARIOS = {
    CONTROLLABLE_CURVATURE: _inherited_only(-1.0),
    CONTROLLABLE_SHALLOW_CURVATURE: _inherited_only(-0.25),
}


class InheritedPrecisionExperiment(SeededExperiment):
    """Test 13's follow-up: whether precision calibrates from inherited experiments alone.

    A controllable child inherits its parent's experiments at a fixed substrate. Every squared
    inherited displacement differs and exceeds the child's desired variance, so the child adds no
    local noise, and its quadratic experiments come entirely from its parent. Its goal curves down
    along its value with curvature 1 or 0.25. Precision credit should settle at that curvature in
    the instrument's units, biased toward the prior only by shrinkage.
    """

    def __init__(
        self, solver: InheritedCreditSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = InheritedCreditSolver() if solver is None else solver
        super().__init__(
            name="sip-inherited-precision",
            variants=[
                Variant(
                    label=condition,
                    solver=replace(solver, scenario=scenario, controllable=True),
                )
                for condition, scenario in INHERITED_PRECISION_SCENARIOS.items()
            ],
            plotters=[
                PrecisionCreditPlotter(
                    name="inherited-precision-fixed-points",
                    title="Precision fixed points from inherited experiments",
                    curvatures={
                        condition: -scenario.goal_curvature
                        for condition, scenario in INHERITED_PRECISION_SCENARIOS.items()
                    },
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_inherited_precision_experiment = InheritedPrecisionExperiment()
