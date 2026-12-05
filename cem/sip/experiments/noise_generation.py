"""Noise generation experiment: whether a controllable emitter tops up its experiments as specified.

See `sip.md`, test 13. Its follow-up on precision calibration is `sip-inherited-precision` in
`emitter_credit.py`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, replace
from typing import Any, override

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from efax import NormalNP
from optuna.distributions import IntDistribution
from tjax import JaxRealArray, RngStream
from tjax.dataclasses import field

from cem.framework.graph import Model, ModelResult, NodeConfiguration
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import Inference, InferenceResult, Telemetries, Telemetry
from cem.framework.solver import Solver, int_field
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.credit import Credit
from cem.sip.emitter import Emitter
from cem.sip.instrument import inherit_instrument

from .common import SEED_COUNT, SeededExperiment, bar_chart, seed_runs, with_output_weight
from .datasets import NoiseGenerationProblem, NoiseGenerationState
from .scenarios import NoiseGenerationScenario

_FEATURE_NODE = "feature"


def _largest_change(after: NormalNP, before: NormalNP) -> JaxRealArray:
    """Return the largest absolute change in any natural parameter between two messages."""
    return jnp.maximum(
        jnp.max(jnp.abs(after.mean_times_precision - before.mean_times_precision)),
        jnp.max(jnp.abs(after.negative_half_precision - before.negative_half_precision)),
    )


class NoiseGenerationConfiguration(NodeConfiguration):
    """One emission's local draw and the context that sized it.

    The inherited mean and desired variance are recomputed from the emitter's maps, independently
    of the emission. The displacement is the noised observation's mean less the raw observation's,
    and the instrument shift is the noised instrument's mean less the inherited instrument's. The
    noised instrument mean is before gain. Each change is the largest absolute change in a natural
    parameter that the noise made: to the observation, to the instrument, and to either one's
    precision. The gained precision ratio is the outgoing observation's precision over the noised
    observation's.
    """

    inherited_mean: JaxRealArray  # scalar
    desired_variance: JaxRealArray  # scalar
    local_variance: JaxRealArray  # scalar
    displacement: JaxRealArray  # scalar
    instrument_shift: JaxRealArray  # scalar
    noised_instrument_mean: JaxRealArray  # scalar
    observation_change: JaxRealArray  # scalar
    instrument_change: JaxRealArray  # scalar
    precision_change: JaxRealArray  # scalar
    gained_precision_ratio: JaxRealArray  # scalar


class NoiseGenerationModel(Model):
    """A controllable emitter at a fixed context, whose every emission resamples its local draw.

    The observation and instrument maps are affine with unit weight, so the inherited instrument's
    mean is the predictor instrument's pooled mean. The desired variance map has zero weight and a
    bias of log V_desired. Nothing trains: the loss is zero.
    """

    observation_map: GaussianNeuralProjection
    instrument_map: GaussianNeuralProjection
    desired_variance_map: GaussianNeuralProjection
    goal_baseline_map: GaussianNeuralProjection
    goal_moment_map: GaussianNeuralProjection

    @classmethod
    def create(
        cls, scenario: NoiseGenerationScenario, *, streams: Mapping[str, RngStream]
    ) -> NoiseGenerationModel:
        def projection(out_features: int = 1) -> GaussianNeuralProjection:
            return GaussianNeuralProjection.create(
                in_features=1, out_features=out_features, streams=streams
            )

        instrument_map = with_output_weight(projection(), 1.0)
        instrument_map = eqx.tree_at(
            lambda p: p.layers[0].bias.value,
            instrument_map,
            jnp.zeros_like(instrument_map.layers[0].bias.value),
        )
        desired_variance_map = with_output_weight(projection(), 0.0)
        desired_variance_map = eqx.tree_at(
            lambda p: p.layers[0].bias.value,
            desired_variance_map,
            jnp.full_like(
                desired_variance_map.layers[0].bias.value, np.log(scenario.desired_variance)
            ),
        )
        return NoiseGenerationModel(
            observation_map=with_output_weight(projection(), 1.0),
            instrument_map=instrument_map,
            desired_variance_map=desired_variance_map,
            goal_baseline_map=projection(),
            goal_moment_map=projection(out_features=3),
        )

    def emitter(self) -> Emitter:
        """Assemble a controllable emitter from the maps."""
        return Emitter.from_maps(
            observation_map=self.observation_map,
            instrument_map=self.instrument_map,
            desired_variance_map=self.desired_variance_map,
            credit=Credit.from_maps(self.goal_baseline_map, self.goal_moment_map),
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
        """Emit once and record the local draw against the context's top-up rule."""
        assert isinstance(observation, NoiseGenerationState)
        emitter = self.emitter()
        emission = emitter.emit(
            streams["inference"].key(),
            observation_content=observation.content,
            predictor=observation.predictor,
            gain_observation=observation.gain,
        )
        inherited = inherit_instrument(emitter.instrument_map, observation.predictor.instrument)
        log_desired_variance = emitter.desired_variance_map.infer(
            observation.predictor.instrument
        ).mean()
        raw = emission.raw_observation.to_precision_parametrization()
        noised = emission.noised_observation.to_precision_parametrization()
        inherited_moments = inherited.to_precision_parametrization()
        noised_instrument = emission.noised_instrument.to_precision_parametrization()
        outgoing = emission.message.observation.to_precision_parametrization()
        configuration = NoiseGenerationConfiguration(
            inherited_mean=inherited_moments.mean[0],
            desired_variance=jnp.exp(log_desired_variance[0]),
            local_variance=emission.local_variance[0],
            displacement=noised.mean[0] - raw.mean[0],
            instrument_shift=noised_instrument.mean[0] - inherited_moments.mean[0],
            noised_instrument_mean=noised_instrument.mean[0],
            observation_change=_largest_change(
                emission.noised_observation, emission.raw_observation
            ),
            instrument_change=_largest_change(emission.noised_instrument, inherited),
            precision_change=jnp.maximum(
                jnp.abs(noised.precision[0] - raw.precision[0]),
                jnp.abs(noised_instrument.precision[0] - inherited_moments.precision[0]),
            ),
            gained_precision_ratio=outgoing.precision[0] / noised.precision[0],
        )
        return ModelResult(
            loss=jnp.zeros(()),
            configurations=frozendict({_FEATURE_NODE: configuration}),
            state=state,
        )


class NoiseGenerationTelemetry(Telemetry):
    """Record every held-out emission's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> NoiseGenerationConfiguration:
        configuration = inference_result.model_configuration[_FEATURE_NODE]
        assert isinstance(configuration, NoiseGenerationConfiguration)
        return configuration


@dataclass(frozen=True)
class NoiseGenerationScores:
    """One context's local draws against the top-up rule.

    The rule's variance is max(0, V_desired - μ̃²_inh), and its second moment is the expected
    square of the noised instrument mean, max(V_desired, μ̃²_inh). The local variance is the
    emitter's mean recorded local variance, and its spread the range across emissions, which a
    fixed context makes zero. The displacement variance and the instrument second moment are the
    sample estimates over the held-out emissions. The mismatch is the largest gap between an
    emission's displacement and its instrument shift. The largest displacement and the largest
    changes are maxima over emissions.
    """

    inherited_mean: float
    desired_variance: float
    rule_variance: float
    local_variance: float
    local_variance_spread: float
    displacement_variance: float
    rule_second_moment: float
    instrument_second_moment: float
    mismatch: float
    largest_displacement: float
    observation_change: float
    instrument_change: float
    precision_change: float
    gained_precision_ratio: float


def score_noise_generation_run(run: Run) -> NoiseGenerationScores:
    samples = run.inference_results.telemetries[NoiseGenerationTelemetry()]
    assert isinstance(samples, NoiseGenerationConfiguration)

    def scalars(values: JaxRealArray) -> np.ndarray:
        return np.asarray(values).ravel()

    inherited_mean = float(scalars(samples.inherited_mean).mean())
    desired_variance = float(scalars(samples.desired_variance).mean())
    local_variance = scalars(samples.local_variance)
    displacement = scalars(samples.displacement)
    squared_inherited_mean = inherited_mean**2
    return NoiseGenerationScores(
        inherited_mean=inherited_mean,
        desired_variance=desired_variance,
        rule_variance=max(0.0, desired_variance - squared_inherited_mean),
        local_variance=float(local_variance.mean()),
        local_variance_spread=float(np.ptp(local_variance)),
        displacement_variance=float(np.var(displacement)),
        rule_second_moment=max(desired_variance, squared_inherited_mean),
        instrument_second_moment=float(np.mean(np.square(scalars(samples.noised_instrument_mean)))),
        mismatch=float(np.max(np.abs(displacement - scalars(samples.instrument_shift)))),
        largest_displacement=float(np.max(np.abs(displacement))),
        observation_change=float(np.max(scalars(samples.observation_change))),
        instrument_change=float(np.max(scalars(samples.instrument_change))),
        precision_change=float(np.max(scalars(samples.precision_change))),
        gained_precision_ratio=float(scalars(samples.gained_precision_ratio).mean()),
    )


class NoiseGenerationSolver(Solver[NoiseGenerationProblem]):
    """Resample the local draw in a fixed context.

    The model has nothing to train, so training takes the one step that the framework requires.
    """

    _: KW_ONLY
    scenario: NoiseGenerationScenario = eqx.field(default_factory=NoiseGenerationScenario)
    training_examples: int = int_field(default=1, domain=IntDistribution(1, 1))
    training_batch_size: int = int_field(default=1, domain=IntDistribution(1, 1))
    inference_examples: int = int_field(default=4096, domain=IntDistribution(1, 1 << 16, log=True))
    inference_batch_size: int = int_field(
        default=1024, domain=IntDistribution(1, 1 << 12, log=True)
    )

    @override
    def problem(self) -> NoiseGenerationProblem:
        return NoiseGenerationProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        return NoiseGenerationModel.create(self.scenario, streams=streams)


class NoiseGenerationPlotter(Plotter):
    """Compare each context's local draws with the top-up rule.

    The bars show the rule's variance and second moment beside their sample estimates. The seed
    scores record every score.
    """

    _: KW_ONLY
    conditions: Sequence[str] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((NoiseGenerationTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [score_noise_generation_run(run) for run in seed_runs(runs, condition)]
            for condition in self.conditions
        }

        def values(attribute: str) -> list[list[float]]:
            return [
                [getattr(score, attribute) for score in seed_scores]
                for seed_scores in scores.values()
            ]

        return bar_chart(
            list(self.conditions),
            {
                "rule variance": ("Rule's local variance", values("rule_variance")),
                "displacement variance": (
                    "Variance of the displacement",
                    values("displacement_variance"),
                ),
                "rule second moment": (
                    "Rule's instrument second moment",
                    values("rule_second_moment"),
                ),
                "instrument second moment": (
                    "Mean squared noised instrument",
                    values("instrument_second_moment"),
                ),
            },
        ) | {
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            }
        }


NO_INHERITED_EXPERIMENT = "No inherited experiment"
PARTIAL_TOP_UP = "Partial top-up"
OVERSHOOT = "Overshoot"
NEGATIVE_OVERSHOOT = "Negative overshoot"
NOISE_GENERATION_SCENARIOS = {
    NO_INHERITED_EXPERIMENT: NoiseGenerationScenario(predictor_instrument=0.0),
    PARTIAL_TOP_UP: NoiseGenerationScenario(predictor_instrument=0.7),
    OVERSHOOT: NoiseGenerationScenario(predictor_instrument=1.5),
    NEGATIVE_OVERSHOOT: NoiseGenerationScenario(predictor_instrument=-2.0),
}


class NoiseGenerationExperiment(SeededExperiment):
    """Test 13: whether a controllable emitter tops up its experiments to the desired variance.

    Each condition holds the predictor instruments fixed, with unit desired variance and gain 0.5,
    and resamples the local draw. With no inherited experiment, the local draw supplies the whole
    desired variance. A partial top-up fills the gap that a smaller inherited displacement leaves.
    In both overshoot cases, the squared inherited displacement exceeds the desired variance, so
    the emitter adds no noise.
    """

    def __init__(
        self, solver: NoiseGenerationSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = NoiseGenerationSolver() if solver is None else solver
        super().__init__(
            name="sip-noise-generation",
            variants=[
                Variant(label=condition, solver=replace(solver, scenario=scenario))
                for condition, scenario in NOISE_GENERATION_SCENARIOS.items()
            ],
            plotters=[
                NoiseGenerationPlotter(
                    name="noise-generation",
                    title="Local draws against the top-up rule",
                    conditions=list(NOISE_GENERATION_SCENARIOS),
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_noise_generation_experiment = NoiseGenerationExperiment()
