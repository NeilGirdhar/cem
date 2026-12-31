"""Causal value experiment: whether purification removes confounding from the predicted return.

See `sip.md`, test 15.
"""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, replace
from typing import Any, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from optuna.distributions import FloatDistribution, IntDistribution
from tjax import JaxRealArray, RngStream
from tjax.dataclasses import field

from cem.framework.graph import DisGradientTransformation, Model, ModelResult, NodeConfiguration
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import Inference, InferenceResult, Telemetries, Telemetry
from cem.framework.solver import Solver, bool_field, float_field, int_field
from cem.sip.settings import TDSettings
from cem.sip.td_error import TDError

from .common import SEED_COUNT, SeededExperiment, bar_chart, seed_runs
from .datasets import CausalValueProblem, CausalValueState
from .prediction import sgd_gradient_transformations
from .scenarios import ConfoundedRewardScenario
from .td_trajectories import TDTrajectoryModel

_REWARD_NODE = "reward"


class CausalValueConfiguration(NodeConfiguration):
    """A trajectory's prospects, rewards, injected noise, and the predicted return at each step.

    The predicted means come from the prediction map at each step's prospect. The confounding
    objective averages the trajectory's steps after the first.
    """

    prospects: JaxRealArray  # (steps + 1,)
    injected_noise: JaxRealArray  # (steps + 1,)
    rewards: JaxRealArray  # (steps + 1,)
    predicted_means: JaxRealArray  # (steps + 1,)
    confounding_objective: JaxRealArray  # scalar
    uncertainty_weight: JaxRealArray  # scalar


class CausalValueModel(TDTrajectoryModel):
    """A reward feature's TD-error circuit that reads a confounded prospect's message.

    With purification, the circuit's full loss trains the prediction map, including the
    confounding objective from the witnesses over the prospect's instrument. Without it, the loss
    leaves out every witness objective, so the reconstruction and uncertainty losses alone train
    the prediction. The loss averages the trajectory's steps after the first.
    """

    scenario: ConfoundedRewardScenario = eqx.field(static=True)
    purify: bool = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        scenario: ConfoundedRewardScenario,
        *,
        purify: bool,
        td_settings: TDSettings,
        streams: Mapping[str, RngStream],
    ) -> CausalValueModel:
        td_error = TDError.create(
            1,
            predictor_features=1,
            discount=scenario.discount,
            td_settings=td_settings,
            causal_gain=1.0,
            streams=streams,
        )
        return CausalValueModel(
            prediction_map=td_error.prediction_map,
            witnesses=td_error.witnesses,
            discount=td_error.discount,
            uncertainty_weight=td_error.uncertainty_weight,
            variance_scale=td_error.variance_scale,
            fixed_uncertainty_weight=td_error.fixed_uncertainty_weight,
            scenario=scenario,
            purify=purify,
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
        """Step the TD-error circuit through the trajectory and predict the return at each step."""
        assert isinstance(observation, CausalValueState)
        outputs = self.step_through(
            observation.predictor, observation.reward, streams=streams, inference=inference
        )
        losses = [
            output.loss if self.purify else output.loss - output.objectives.loss
            for output in outputs
        ]
        prediction = jax.vmap(self.prediction_map.infer)(observation.predictor.observation)
        sample = observation.sample
        configuration = CausalValueConfiguration(
            prospects=sample.prospects,
            injected_noise=sample.injected_noise,
            rewards=sample.rewards,
            predicted_means=prediction.mean()[:, 0],
            confounding_objective=jnp.mean(
                jnp.stack([output.confounding_objective for output in outputs])
            ),
            uncertainty_weight=self.uncertainty_weight.value[0],
        )
        return ModelResult(
            loss=jnp.mean(jnp.stack(losses)),
            configurations=frozendict({_REWARD_NODE: configuration}),
            state=state,
        )


class CausalValueTelemetry(Telemetry):
    """Record every held-out trajectory's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> CausalValueConfiguration:
        configuration = inference_result.model_configuration[_REWARD_NODE]
        assert isinstance(configuration, CausalValueConfiguration)
        return configuration


@dataclass(frozen=True)
class CausalValueScores:
    """One run's learned value slope against the confounded and causal references.

    The learned slope and intercept regress the predicted mean on the prospect over the held-out
    steps. The TD fixed-point slope is where linear TD settles without purification, and the causal
    slope is the prospect's effect on reward. The sample slopes estimate both references from the
    held-out transitions, each reward paired with the prospect it pays for and the next one: linear
    TD solves E[P (r + γ b P') - b P²] = 0, and the instrumental estimate replaces the first P by
    the injected noise. The final uncertainty weight is the run's weight after training.
    """

    learned_slope: float
    learned_intercept: float
    td_fixed_point_slope: float
    causal_slope: float
    sample_td_slope: float
    sample_instrumental_slope: float
    confounding_objective: float
    final_uncertainty_weight: float


def score_causal_value_run(run: Run, scenario: ConfoundedRewardScenario) -> CausalValueScores:
    samples = run.inference_results.telemetries[CausalValueTelemetry()]
    assert isinstance(samples, CausalValueConfiguration)

    def per_step(values: JaxRealArray) -> np.ndarray:
        return np.asarray(values).reshape(-1, scenario.steps + 1)

    prospects = per_step(samples.prospects)
    predicted = per_step(samples.predicted_means)
    slope, intercept = np.polyfit(prospects.ravel(), predicted.ravel(), 1)
    current, following = prospects[:, :-1].ravel(), prospects[:, 1:].ravel()
    rewards = per_step(samples.rewards)[:, 1:].ravel()
    noise = per_step(samples.injected_noise)[:, :-1].ravel()
    difference = current - scenario.discount * following
    return CausalValueScores(
        learned_slope=float(slope),
        learned_intercept=float(intercept),
        td_fixed_point_slope=scenario.td_fixed_point_slope(),
        causal_slope=scenario.effect,
        sample_td_slope=float((current @ rewards) / (current @ difference)),
        sample_instrumental_slope=float((noise @ rewards) / (noise @ difference)),
        confounding_objective=float(np.mean(np.asarray(samples.confounding_objective))),
        final_uncertainty_weight=float(np.mean(np.asarray(samples.uncertainty_weight))),
    )


class CausalValueSolver(Solver[CausalValueProblem]):
    """Train a TD-error circuit on trajectories of the confounded prospect.

    Like the mismatch circuit's purification experiments, it uses SGD, because Adam's
    normalization and momentum defeat the proportional witness's damping. The uncertainty weight
    scales the TD-error circuit's uncertainty loss. An uncertainty weight that starts at one can
    delay purification, so the training budget leaves time for it to finish. The variance scale here
    is about five, which slows the witnesses' correction in proportion, and the learning rate makes
    up for it.
    """

    _: KW_ONLY
    scenario: ConfoundedRewardScenario = eqx.field(default_factory=ConfoundedRewardScenario)
    purify: bool = bool_field(default=True)
    uncertainty_weight: float = eqx.field(static=True, default=1.0)
    fixed_uncertainty_weight: bool = eqx.field(static=True, default=False)
    training_examples: int = int_field(default=16384, domain=IntDistribution(1, 1 << 16, log=True))
    training_batch_size: int = int_field(default=64, domain=IntDistribution(1, 1 << 10, log=True))
    learning_rate: float = float_field(
        default=0.05, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    meta_learning_rate: float = float_field(
        default=0.01, domain=FloatDistribution(1e-6, 1.0, log=True)
    )
    inference_examples: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))
    inference_batch_size: int = int_field(default=256, domain=IntDistribution(1, 1 << 12, log=True))

    @override
    def problem(self) -> CausalValueProblem:
        return CausalValueProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        return CausalValueModel.create(
            self.scenario,
            purify=self.purify,
            td_settings=TDSettings(
                uncertainty_weight=self.uncertainty_weight,
                fixed_uncertainty_weight=self.fixed_uncertainty_weight,
            ),
            streams=streams,
        )

    @override
    def gradient_transformations(self) -> DisGradientTransformation:
        return sgd_gradient_transformations(self.learning_rate, self.meta_learning_rate)


class CausalValuePlotter(Plotter):
    """Compare each arm's learned value slope with the confounded and causal slopes.

    The seed scores record every slope.
    """

    _: KW_ONLY
    scenario: ConfoundedRewardScenario = field(static=True)
    conditions: Sequence[str] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((CausalValueTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_causal_value_run(run, self.scenario) for run in seed_runs(runs, condition)
            ]
            for condition in self.conditions
        }

        def values(attribute: str) -> list[list[float]]:
            return [
                [getattr(score, attribute) for score in seed_scores]
                for seed_scores in scores.values()
            ]

        references = len(self.conditions)
        return bar_chart(
            list(self.conditions),
            {
                "learned": ("Learned slope", values("learned_slope")),
                "td fixed point": (
                    "Linear TD fixed point",
                    [[self.scenario.td_fixed_point_slope()]] * references,
                ),
                "causal": ("Causal slope", [[self.scenario.effect]] * references),
            },
        ) | {
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            }
        }


RECONSTRUCTION = "Reconstruction"
PURIFICATION = "Purification"
PURIFICATION_WITHOUT_UNCERTAINTY_LOSS = "Purification without uncertainty loss"
PURIFICATION_WITH_ADAPTIVE_UNCERTAINTY_WEIGHT = "Purification with adaptive uncertainty weight"
CAUSAL_VALUE_ARMS = (
    RECONSTRUCTION,
    PURIFICATION,
    PURIFICATION_WITHOUT_UNCERTAINTY_LOSS,
    PURIFICATION_WITH_ADAPTIVE_UNCERTAINTY_WEIGHT,
)


class CausalValueExperiment(SeededExperiment):
    """Test 15: whether purification makes the predicted return causal under confounding.

    A persistent hidden variable drives a prospect and the reward that it earns. The prospect's
    injected noise is its instrument. Reconstruction alone should settle at the linear TD fixed
    point, which the confounder biases. With purification, the witnesses over the instrument
    should move the value slope to the prospect's causal effect. The third arm purifies without
    the uncertainty loss, to separate its effect on purification from the witnesses' own. The
    fourth starts the uncertainty weight at one and adapts it, so it should reach the causal effect
    once the weight has fallen to zero.
    """

    def __init__(self, solver: CausalValueSolver | None = None, *, seeds: int = SEED_COUNT) -> None:
        solver = CausalValueSolver() if solver is None else solver
        super().__init__(
            name="sip-causal-value",
            variants=[
                Variant(
                    label=RECONSTRUCTION,
                    solver=replace(solver, purify=False, fixed_uncertainty_weight=True),
                ),
                Variant(
                    label=PURIFICATION,
                    solver=replace(solver, purify=True, fixed_uncertainty_weight=True),
                ),
                Variant(
                    label=PURIFICATION_WITHOUT_UNCERTAINTY_LOSS,
                    solver=replace(
                        solver, purify=True, uncertainty_weight=0.0, fixed_uncertainty_weight=True
                    ),
                ),
                Variant(
                    label=PURIFICATION_WITH_ADAPTIVE_UNCERTAINTY_WEIGHT,
                    solver=replace(solver, purify=True),
                ),
            ],
            plotters=[
                CausalValuePlotter(
                    name="causal-value",
                    title="Value slopes under a confounded prospect",
                    scenario=solver.scenario,
                    conditions=CAUSAL_VALUE_ARMS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_causal_value_experiment = CausalValueExperiment()
