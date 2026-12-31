"""Return moments experiment: whether the TD-error circuit calibrates its predicted return.

See `sip.md`, test 14.
"""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, replace
from typing import Any, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from efax import NormalVP
from optuna.distributions import FloatDistribution, IntDistribution
from tjax import JaxRealArray, RngStream
from tjax.dataclasses import field

from cem.framework.graph import DisGradientTransformation, Model, ModelResult, NodeConfiguration
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import Inference, InferenceResult, Telemetries, Telemetry
from cem.framework.solver import Solver, float_field, int_field
from cem.sip.model import adam_gradient_transformations
from cem.sip.settings import TDSettings
from cem.sip.td_error import TDError

from .common import SEED_COUNT, SeededExperiment, bar_chart, seed_runs
from .datasets import ReturnMomentsProblem, ReturnMomentsState, state_predictor
from .scenarios import MarkovRewardScenario
from .td_trajectories import TDTrajectoryModel

_REWARD_NODE = "reward"


class ReturnMomentsConfiguration(NodeConfiguration):
    """The predicted return at every state, and the trajectory's mean losses.

    The predicted means and variances come from the prediction map at each state's one-hot
    predictor. The losses average the trajectory's steps after the first, whose delayed prediction
    reads the initial feature state rather than a state of the chain.
    """

    predicted_means: JaxRealArray  # (states,)
    predicted_variances: JaxRealArray  # (states,)
    reconstruction_loss: JaxRealArray  # scalar
    uncertainty_loss: JaxRealArray  # scalar
    confounding_objective: JaxRealArray  # scalar
    uncertainty_weight: JaxRealArray  # scalar


class ReturnMomentsModel(TDTrajectoryModel):
    """A reward feature's TD-error circuit, reading the chain's state from a one-hot predictor.

    The loss averages the circuit's loss over the trajectory's steps after the first.
    """

    scenario: MarkovRewardScenario = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        scenario: MarkovRewardScenario,
        *,
        td_settings: TDSettings,
        streams: Mapping[str, RngStream],
    ) -> ReturnMomentsModel:
        td_error = TDError.create(
            1,
            predictor_features=scenario.states,
            discount=scenario.discount,
            td_settings=td_settings,
            causal_gain=1.0,
            streams=streams,
        )
        return ReturnMomentsModel(
            prediction_map=td_error.prediction_map,
            witnesses=td_error.witnesses,
            discount=td_error.discount,
            uncertainty_weight=td_error.uncertainty_weight,
            variance_scale=td_error.variance_scale,
            fixed_uncertainty_weight=td_error.fixed_uncertainty_weight,
            scenario=scenario,
        )

    def state_predictions(self) -> NormalVP:
        """Return the predicted return at each state, with a leading state axis."""
        probes = state_predictor(jnp.arange(self.scenario.states), self.scenario.states)
        return jax.vmap(self.prediction_map.infer)(probes.observation).to_variance_parametrization()

    @override
    def infer(
        self,
        observation: object,
        state: object,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> ModelResult:
        """Step the TD-error circuit through the trajectory and predict the return at each state."""
        assert isinstance(observation, ReturnMomentsState)
        outputs = self.step_through(
            observation.predictor, observation.reward, streams=streams, inference=inference
        )

        def mean(values: list[JaxRealArray]) -> JaxRealArray:
            return jnp.mean(jnp.stack(values))

        prediction = self.state_predictions()
        configuration = ReturnMomentsConfiguration(
            predicted_means=prediction.mean[:, 0],
            predicted_variances=prediction.variance[:, 0],
            reconstruction_loss=mean([output.reconstruction_loss for output in outputs]),
            uncertainty_loss=mean([output.uncertainty_loss for output in outputs]),
            confounding_objective=mean([output.confounding_objective for output in outputs]),
            uncertainty_weight=self.uncertainty_weight.value[0],
        )
        return ModelResult(
            loss=mean([output.loss for output in outputs]),
            configurations=frozendict({_REWARD_NODE: configuration}),
            state=state,
        )


class ReturnMomentsTelemetry(Telemetry):
    """Record every held-out trajectory's configuration."""

    @override
    def inference_snapshot(
        self,
        inference: Inference,
        inference_result: InferenceResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> ReturnMomentsConfiguration:
        configuration = inference_result.model_configuration[_REWARD_NODE]
        assert isinstance(configuration, ReturnMomentsConfiguration)
        return configuration


@dataclass(frozen=True)
class UncertaintyArm:
    """An arm's uncertainty weight, which is either fixed or adaptive.

    An adaptive weight starts at `weight` and falls to zero once the prediction is calibrated, so
    its fixed point is that of no uncertainty loss.
    """

    weight: float
    adaptive: bool = False

    @property
    def fixed_point_weight(self) -> float:
        """The uncertainty weight at which the arm's variance settles."""
        return 0.0 if self.adaptive else self.weight


@dataclass(frozen=True)
class ReturnMomentsScores:
    """One run's predicted return moments at each state against the known ones.

    The return means V and variances M solve the chain's Bellman equations. The fixed-point
    variances are those at which the TD fit with the arm's settled uncertainty weight settles when
    its means are calibrated; they equal M with no uncertainty loss. The final uncertainty weight
    is the run's weight after training. Each error is the largest over
    states: of the absolute mean error, and of the predicted variance's relative error against M
    and against the fixed point. The variance ratio is the mean over states of the predicted
    variance over M. The confounding objective is the held-out mean, which inactive witnesses keep
    at zero.
    """

    final_uncertainty_weight: float
    return_means: list[float]
    return_variances: list[float]
    fixed_point_variances: list[float]
    predicted_means: list[float]
    predicted_variances: list[float]
    mean_error: float
    variance_error: float
    fixed_point_error: float
    variance_ratio: float
    confounding_objective: float


def score_return_moments_run(
    run: Run, scenario: MarkovRewardScenario, arm: UncertaintyArm
) -> ReturnMomentsScores:
    samples = run.inference_results.telemetries[ReturnMomentsTelemetry()]
    assert isinstance(samples, ReturnMomentsConfiguration)

    def per_state(values: JaxRealArray) -> np.ndarray:
        """Average the held-out trajectories, which share one prediction at each state."""
        return np.asarray(values).reshape(-1, scenario.states).mean(axis=0)

    means = scenario.return_means()
    variances = scenario.return_variances()
    fixed_points = scenario.penalized_variances(arm.fixed_point_weight)
    predicted_means = per_state(samples.predicted_means)
    predicted_variances = per_state(samples.predicted_variances)
    return ReturnMomentsScores(
        final_uncertainty_weight=float(np.mean(np.asarray(samples.uncertainty_weight))),
        return_means=means.tolist(),
        return_variances=variances.tolist(),
        fixed_point_variances=fixed_points.tolist(),
        predicted_means=predicted_means.tolist(),
        predicted_variances=predicted_variances.tolist(),
        mean_error=float(np.max(np.abs(predicted_means - means))),
        variance_error=float(np.max(np.abs(predicted_variances / variances - 1.0))),
        fixed_point_error=float(np.max(np.abs(predicted_variances / fixed_points - 1.0))),
        variance_ratio=float(np.mean(predicted_variances / variances)),
        confounding_objective=float(np.mean(np.asarray(samples.confounding_objective))),
    )


class ReturnMomentsSolver(Solver[ReturnMomentsProblem]):
    """Train a TD-error circuit on trajectories of the chain, then read its predictions.

    Each training batch holds whole trajectories, and every step of every trajectory contributes
    to one update.
    """

    _: KW_ONLY
    scenario: MarkovRewardScenario = eqx.field(default_factory=MarkovRewardScenario)
    uncertainty_weight: float = eqx.field(static=True, default=0.0)
    fixed_uncertainty_weight: bool = eqx.field(static=True, default=False)
    prediction_hidden_features: int = eqx.field(static=True, default=32)
    training_examples: int = int_field(default=2048, domain=IntDistribution(1, 1 << 16, log=True))
    training_batch_size: int = int_field(default=64, domain=IntDistribution(1, 1 << 10, log=True))
    learning_rate: float = float_field(
        default=0.003, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    meta_learning_rate: float = float_field(
        default=0.01, domain=FloatDistribution(1e-6, 1.0, log=True)
    )
    inference_examples: int = int_field(default=64, domain=IntDistribution(1, 1 << 12, log=True))
    inference_batch_size: int = int_field(default=64, domain=IntDistribution(1, 1 << 12, log=True))

    @override
    def problem(self) -> ReturnMomentsProblem:
        return ReturnMomentsProblem(self.scenario)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        td_settings = TDSettings(
            uncertainty_weight=self.uncertainty_weight,
            fixed_uncertainty_weight=self.fixed_uncertainty_weight,
            prediction_hidden_features=self.prediction_hidden_features,
        )
        return ReturnMomentsModel.create(self.scenario, td_settings=td_settings, streams=streams)

    @override
    def gradient_transformations(self) -> DisGradientTransformation:
        return adam_gradient_transformations(self.learning_rate, self.meta_learning_rate)


class ReturnMomentsPlotter(Plotter):
    """Compare each condition's predicted return moments with the known ones.

    The bars show the mean ratio of predicted variance to return variance, the same ratio for the
    fixed point, and the largest mean error. The seed scores record every state's moments.
    """

    _: KW_ONLY
    scenario: MarkovRewardScenario = field(static=True)
    arms: Mapping[str, UncertaintyArm] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((ReturnMomentsTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_return_moments_run(run, self.scenario, arm)
                for run in seed_runs(runs, condition)
            ]
            for condition, arm in self.arms.items()
        }

        def values(attribute: str) -> list[list[float]]:
            return [
                [getattr(score, attribute) for score in seed_scores]
                for seed_scores in scores.values()
            ]

        variances = self.scenario.return_variances()
        fixed_point_ratios = [
            [float(np.mean(self.scenario.penalized_variances(arm.fixed_point_weight) / variances))]
            for arm in self.arms.values()
        ]
        return bar_chart(
            list(self.arms),
            {
                "variance ratio": (
                    "Predicted variance over return variance",
                    values("variance_ratio"),
                ),
                "fixed point ratio": (
                    "Fixed-point variance over return variance",
                    fixed_point_ratios,
                ),
                "mean error": ("Largest mean error", values("mean_error")),
            },
        ) | {
            "seed scores": {
                condition: [asdict(score) for score in seed_scores]
                for condition, seed_scores in scores.items()
            }
        }


WITHOUT_UNCERTAINTY_LOSS = "Without uncertainty loss"
WITH_UNCERTAINTY_LOSS = "With uncertainty loss"
ADAPTIVE_UNCERTAINTY_WEIGHT = "Adaptive uncertainty weight"
UNCERTAINTY_ARMS = {
    WITHOUT_UNCERTAINTY_LOSS: UncertaintyArm(0.0),
    WITH_UNCERTAINTY_LOSS: UncertaintyArm(1.0),
    ADAPTIVE_UNCERTAINTY_WEIGHT: UncertaintyArm(1.0, adaptive=True),
}


def uncertainty_variants(solver: ReturnMomentsSolver) -> list[Variant]:
    """Return one variant for each uncertainty arm."""
    return [
        Variant(
            label=label,
            solver=replace(
                solver, uncertainty_weight=arm.weight, fixed_uncertainty_weight=not arm.adaptive
            ),
        )
        for label, arm in UNCERTAINTY_ARMS.items()
    ]


class ReturnMomentsExperiment(SeededExperiment):
    """Test 14: whether the TD-error circuit predicts a Markov chain's return moments.

    A reward feature reads the chain's state and learns to predict its discounted return. Without
    the uncertainty loss, the predicted mean and variance should match the return's at every state.
    With it, the mean should stay calibrated while the variance settles at the fixed point that
    the loss's downward pressure predicts. With an adaptive uncertainty weight, the weight should
    fall to zero and the variance should match the return's.
    """

    def __init__(
        self, solver: ReturnMomentsSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = ReturnMomentsSolver() if solver is None else solver
        super().__init__(
            name="sip-return-moments",
            variants=uncertainty_variants(solver),
            plotters=[
                ReturnMomentsPlotter(
                    name="return-moments",
                    title="Predicted return moments under each uncertainty weight",
                    scenario=solver.scenario,
                    arms=UNCERTAINTY_ARMS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_return_moments_experiment = ReturnMomentsExperiment()
