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
from jax import tree
from optuna.distributions import FloatDistribution, IntDistribution
from tjax import JaxRealArray, RngStream
from tjax.dataclasses import field

from cem.framework.graph import FixedParameter, Model, ModelResult, NodeConfiguration
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import Inference, InferenceResult, Telemetries, Telemetry
from cem.framework.solver import Solver, float_field, int_field
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.messages import InstrumentedMessage
from cem.sip.settings import TDSettings
from cem.sip.td_error import TDError
from cem.sip.witness import Witnesses

from .common import SEED_COUNT, SeededExperiment, bar_chart, seed_runs
from .datasets import ReturnMomentsProblem, ReturnMomentsState, state_predictor
from .scenarios import MarkovRewardScenario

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


class ReturnMomentsModel(Model):
    """A reward feature's TD-error circuit, reading the chain's state from a one-hot predictor.

    The model stores the circuit's maps and fixed settings and assembles the circuit for each
    example, which is one trajectory that the circuit steps through from a fresh feature state.
    The loss averages the circuit's loss over the trajectory's steps after the first.
    """

    prediction_map: GaussianNeuralProjection
    witnesses: Witnesses
    discount: FixedParameter[JaxRealArray]
    uncertainty_weight: FixedParameter[JaxRealArray]
    scenario: MarkovRewardScenario = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        scenario: MarkovRewardScenario,
        *,
        td_settings: TDSettings,
        streams: Mapping[str, RngStream],
    ) -> ReturnMomentsModel:
        if td_settings.discount != scenario.discount:
            msg = "The TD-error circuit must discount as the scenario does"
            raise ValueError(msg)
        td_error = TDError.create(
            1, predictor_features=scenario.states, td_settings=td_settings, streams=streams
        )
        return ReturnMomentsModel(
            prediction_map=td_error.prediction_map,
            witnesses=td_error.witnesses,
            discount=td_error.discount,
            uncertainty_weight=td_error.uncertainty_weight,
            scenario=scenario,
        )

    def td_error(self) -> TDError:
        """Assemble the TD-error circuit, starting from the initial feature state."""
        return TDError(
            prediction_map=self.prediction_map,
            witnesses=self.witnesses,
            discount=self.discount,
            uncertainty_weight=self.uncertainty_weight,
            last_predictor_index=eqx.nn.StateIndex(
                InstrumentedMessage.initial(self.scenario.states)
            ),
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
        """Step the TD-error circuit through the trajectory and predict the return at each state."""
        assert isinstance(observation, ReturnMomentsState)
        td_error = self.td_error()
        td_state = eqx.nn.State(td_error)
        losses = []
        reconstruction_losses = []
        uncertainty_losses = []
        confounding_objectives = []
        for step in range(self.scenario.steps + 1):
            predictor, reward = tree.map(
                lambda leaf, step=step: leaf[step], (observation.predictor, observation.reward)
            )
            td_state, outputs = td_error.step(
                td_state,
                reward_observation=reward,
                predictor=predictor,
                streams=streams,
                inference=inference,
            )
            if step > 0:
                losses.append(outputs.loss)
                reconstruction_losses.append(outputs.reconstruction_loss)
                uncertainty_losses.append(outputs.uncertainty_loss)
                confounding_objectives.append(outputs.confounding_objective)
        probes = state_predictor(jnp.arange(self.scenario.states), self.scenario.states)
        prediction = jax.vmap(self.prediction_map.infer)(
            probes.observation
        ).to_variance_parametrization()
        configuration = ReturnMomentsConfiguration(
            predicted_means=prediction.mean[:, 0],
            predicted_variances=prediction.variance[:, 0],
            reconstruction_loss=jnp.mean(jnp.stack(reconstruction_losses)),
            uncertainty_loss=jnp.mean(jnp.stack(uncertainty_losses)),
            confounding_objective=jnp.mean(jnp.stack(confounding_objectives)),
        )
        return ModelResult(
            loss=jnp.mean(jnp.stack(losses)),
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
class ReturnMomentsScores:
    """One run's predicted return moments at each state against the known ones.

    The return means V and variances M solve the chain's Bellman equations. The fixed-point
    variances are those at which the TD fit with this run's uncertainty weight settles when its
    means are calibrated; they equal M with no uncertainty loss. Each error is the largest over
    states: of the absolute mean error, and of the predicted variance's relative error against M
    and against the fixed point. The variance ratio is the mean over states of the predicted
    variance over M. The confounding objective is the held-out mean, which inactive witnesses keep
    at zero.
    """

    uncertainty_weight: float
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
    run: Run, scenario: MarkovRewardScenario, uncertainty_weight: float
) -> ReturnMomentsScores:
    samples = run.inference_results.telemetries[ReturnMomentsTelemetry()]
    assert isinstance(samples, ReturnMomentsConfiguration)

    def per_state(values: JaxRealArray) -> np.ndarray:
        """Average the held-out trajectories, which share one prediction at each state."""
        return np.asarray(values).reshape(-1, scenario.states).mean(axis=0)

    means = scenario.return_means()
    variances = scenario.return_variances()
    fixed_points = scenario.penalized_variances(uncertainty_weight)
    predicted_means = per_state(samples.predicted_means)
    predicted_variances = per_state(samples.predicted_variances)
    return ReturnMomentsScores(
        uncertainty_weight=uncertainty_weight,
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
    prediction_hidden_features: int = eqx.field(static=True, default=32)
    training_examples: int = int_field(default=2048, domain=IntDistribution(1, 1 << 16, log=True))
    training_batch_size: int = int_field(default=64, domain=IntDistribution(1, 1 << 10, log=True))
    learning_rate: float = float_field(
        default=0.003, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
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
            discount=self.scenario.discount,
            uncertainty_weight=self.uncertainty_weight,
            prediction_hidden_features=self.prediction_hidden_features,
        )
        return ReturnMomentsModel.create(self.scenario, td_settings=td_settings, streams=streams)


class ReturnMomentsPlotter(Plotter):
    """Compare each condition's predicted return moments with the known ones.

    The bars show the mean ratio of predicted variance to return variance, the same ratio for the
    fixed point, and the largest mean error. The seed scores record every state's moments.
    """

    _: KW_ONLY
    scenario: MarkovRewardScenario = field(static=True)
    uncertainty_weights: Mapping[str, float] = field(static=True)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((ReturnMomentsTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        scores = {
            condition: [
                score_return_moments_run(run, self.scenario, weight)
                for run in seed_runs(runs, condition)
            ]
            for condition, weight in self.uncertainty_weights.items()
        }

        def values(attribute: str) -> list[list[float]]:
            return [
                [getattr(score, attribute) for score in seed_scores]
                for seed_scores in scores.values()
            ]

        variances = self.scenario.return_variances()
        fixed_point_ratios = [
            [float(np.mean(self.scenario.penalized_variances(weight) / variances))]
            for weight in self.uncertainty_weights.values()
        ]
        return bar_chart(
            list(self.uncertainty_weights),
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
RETURN_MOMENTS_UNCERTAINTY_WEIGHTS = {WITHOUT_UNCERTAINTY_LOSS: 0.0, WITH_UNCERTAINTY_LOSS: 1.0}


class ReturnMomentsExperiment(SeededExperiment):
    """Test 14: whether the TD-error circuit predicts a Markov chain's return moments.

    A reward feature reads the chain's state and learns to predict its discounted return. Without
    the uncertainty loss, the predicted mean and variance should match the return's at every state.
    With it, the mean should stay calibrated while the variance settles at the fixed point that
    the loss's downward pressure predicts.
    """

    def __init__(
        self, solver: ReturnMomentsSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = ReturnMomentsSolver() if solver is None else solver
        super().__init__(
            name="sip-return-moments",
            variants=[
                Variant(label=condition, solver=replace(solver, uncertainty_weight=weight))
                for condition, weight in RETURN_MOMENTS_UNCERTAINTY_WEIGHTS.items()
            ],
            plotters=[
                ReturnMomentsPlotter(
                    name="return-moments",
                    title="Predicted return moments with and without the uncertainty loss",
                    scenario=solver.scenario,
                    uncertainty_weights=RETURN_MOMENTS_UNCERTAINTY_WEIGHTS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_return_moments_experiment = ReturnMomentsExperiment()
