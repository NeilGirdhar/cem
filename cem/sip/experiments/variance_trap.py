"""Variance trap experiment: whether the uncertainty loss frees a broad, wrong value prediction.

See `sip.md`, test 16.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, replace
from typing import Any, override

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from optuna.distributions import FloatDistribution
from tjax import JaxRealArray, RngStream
from tjax.dataclasses import field

from cem.framework.graph import DisGradientTransformation, Model
from cem.framework.plotter import Run, Variant
from cem.framework.plotter.plotter import PlottedSeries, Plotter
from cem.framework.problem import DataSource, Problem
from cem.framework.solution import Telemetries, Telemetry, TrainingResult, TrainingSolution
from cem.framework.solver import float_field

from .common import SEED_COUNT, SeededExperiment, seed_runs
from .prediction import sgd_gradient_transformations
from .return_moments import ReturnMomentsModel, ReturnMomentsSolver
from .scenarios import MarkovRewardScenario


class StatePredictions(eqx.Module):
    """The predicted return's mean and variance at each state."""

    means: JaxRealArray  # (states,)
    variances: JaxRealArray  # (states,)


class StatePredictionsTelemetry(Telemetry):
    """Record the predicted return at each state after every training update.

    Models other than the return moments model record nothing.
    """

    @override
    def training_snapshot(
        self,
        training_solution: TrainingSolution,
        training_result: TrainingResult,
        snapshots: Mapping[Telemetry, Any],
    ) -> StatePredictions | None:
        model = training_solution.inference.assemble_model(
            training_result.solution_state.dis_learnable_parameters.assembled()
        )
        if not isinstance(model, ReturnMomentsModel):
            return None
        prediction = model.state_predictions()
        return StatePredictions(means=prediction.mean[:, 0], variances=prediction.variance[:, 0])


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class VarianceTrapSolver(ReturnMomentsSolver):
    """Train a TD-error circuit on the chain from a broad, wrong initial prediction.

    The prediction map's output weights start at zero, its output bias at the initial mean, and
    its bias variance at the initial variance, so every state's prediction starts at that mean and
    variance, far from its return and broad. The
    circuit learns by SGD: Adam would rescale the small gradients that a broad prediction receives,
    which is the effect under test. Its learning rate lets the uncertainty loss, which moves the
    raw variance by about the learning rate per update, escape within the training budget.
    """

    _: KW_ONLY
    learning_rate: float = float_field(
        default=0.1, domain=FloatDistribution(1e-4, 1.0, log=True), optimize=True
    )
    initial_mean: float = eqx.field(static=True, default=5.0)
    initial_variance: float = eqx.field(static=True, default=100.0)

    @override
    def create_model(
        self,
        data_source: DataSource,
        problem: Problem,
        *,
        streams: Mapping[str, RngStream],
    ) -> Model:
        model = super().create_model(data_source, problem, streams=streams)
        assert isinstance(model, ReturnMomentsModel)
        output = model.prediction_map.layers[-1]
        return eqx.tree_at(
            lambda m: (
                m.prediction_map.layers[-1].weight.value,
                m.prediction_map.layers[-1].bias.value,
                m.prediction_map.layers[-1].bias_raw_variance.value,
            ),
            model,
            (
                jnp.zeros_like(output.weight.value),
                jnp.full_like(output.bias.value, self.initial_mean),
                jnp.full_like(
                    output.bias_raw_variance.value, _inverse_softplus(self.initial_variance)
                ),
            ),
        )

    @override
    def gradient_transformations(self) -> DisGradientTransformation:
        return sgd_gradient_transformations(self.learning_rate)


def _late_window(trajectory: np.ndarray) -> np.ndarray:
    """Return the last quarter of a trajectory over training, along its first axis."""
    return trajectory[-max(1, len(trajectory) // 4) :]


class VarianceTrapPlotter(Plotter):
    """Plot each seed's mean error and variance ratio over training, for each arm.

    The mean error is the root mean square over states of the predicted mean less the return mean,
    and the variance ratio is the mean over states of the predicted variance over the return
    variance. Each seed has its own line. The escape update is the first update after which the
    mean error stays below the escape threshold, or none if it never does. Over the last quarter
    of training, the late bias is each state's mean predicted mean less its return mean, and the
    late variance ratios compare the mean predicted variance with the return variance and with the
    fixed point that the arm's uncertainty weight predicts.
    """

    _: KW_ONLY
    scenario: MarkovRewardScenario = field(static=True)
    uncertainty_weights: Mapping[str, float] = field(static=True)
    escape_threshold: float = field(static=True, default=0.25)
    points: int = field(static=True, default=200)

    @override
    def telemetries(self) -> Telemetries:
        return Telemetries((StatePredictionsTelemetry(),))

    @override
    def plotted_series(self, runs: Sequence[Run]) -> PlottedSeries:
        means = self.scenario.return_means()
        variances = self.scenario.return_variances()

        def trajectories(run: Run) -> tuple[np.ndarray, np.ndarray]:
            predictions = run.training_results.telemetries[StatePredictionsTelemetry()]
            assert isinstance(predictions, StatePredictions)
            shape = (-1, self.scenario.states)
            return (
                np.asarray(predictions.means).reshape(shape),
                np.asarray(predictions.variances).reshape(shape),
            )

        runs_by_arm = {arm: seed_runs(runs, arm) for arm in self.uncertainty_weights}
        errors: dict[str, list[np.ndarray]] = {}
        ratios: dict[str, list[np.ndarray]] = {}
        scores: dict[str, list[dict[str, Any]]] = {}
        for arm, weight in self.uncertainty_weights.items():
            fixed_points = self.scenario.penalized_variances(weight)
            errors[arm], ratios[arm], scores[arm] = [], [], []
            for run in runs_by_arm[arm]:
                predicted_means, predicted_variances = trajectories(run)
                error = np.sqrt(np.mean(np.square(predicted_means - means), axis=1))
                errors[arm].append(error)
                ratios[arm].append(np.mean(predicted_variances / variances, axis=1))
                late_means = _late_window(predicted_means).mean(axis=0)
                late_variances = _late_window(predicted_variances).mean(axis=0)
                scores[arm].append(
                    {
                        "escape_update": _escape_update(error, self.escape_threshold),
                        "initial_mean_error": float(error[0]),
                        "final_mean_error": float(error[-1]),
                        "late_bias": (late_means - means).tolist(),
                        "late_variance_ratio": float(np.mean(late_variances / variances)),
                        "late_fixed_point_ratio": float(np.mean(late_variances / fixed_points)),
                    }
                )
        updates = len(next(iter(errors.values()))[0])
        shown = np.unique(np.linspace(0, updates - 1, self.points).round().astype(int))
        lines = {
            f"{name} {arm} {seed}": [float(value) for value in trajectory[shown]]
            for name, series in (("mean error", errors), ("variance ratio", ratios))
            for arm, arm_trajectories in series.items()
            for seed, trajectory in enumerate(arm_trajectories)
        }
        return {
            "iteration": [int(index) + 1 for index in shown],
            "line plots": {key: key for key in lines},
            **lines,
            "updates": updates,
            "escape threshold": self.escape_threshold,
            "seed scores": scores,
        }


def _escape_update(error: np.ndarray, threshold: float) -> int | None:
    """Return the first update after which the error stays below the threshold, or none."""
    above = np.flatnonzero(error >= threshold)
    if len(above) == 0:
        return 1
    if above[-1] == len(error) - 1:
        return None
    return int(above[-1]) + 2


WITHOUT_UNCERTAINTY_LOSS = "Without uncertainty loss"
WITH_UNCERTAINTY_LOSS = "With uncertainty loss"
VARIANCE_TRAP_UNCERTAINTY_WEIGHTS = {WITHOUT_UNCERTAINTY_LOSS: 0.0, WITH_UNCERTAINTY_LOSS: 1.0}


class VarianceTrapExperiment(SeededExperiment):
    """Test 16: whether the uncertainty loss frees a broad, wrong value prediction.

    Each arm starts the chain's value prediction at a mean of 5 and a variance of 100 at every
    state, and learns by SGD. A broad prediction receives gradients scaled by the inverse of its
    variance, and the bootstrap target inherits that breadth, so without the uncertainty loss the
    prediction should stay broad and its mean move slowly. With it, the variance should fall
    quickly and the mean follow. Over late training, both arms' means are checked for bias.
    """

    def __init__(
        self, solver: VarianceTrapSolver | None = None, *, seeds: int = SEED_COUNT
    ) -> None:
        solver = VarianceTrapSolver() if solver is None else solver
        super().__init__(
            name="sip-variance-trap",
            variants=[
                Variant(label=arm, solver=replace(solver, uncertainty_weight=weight))
                for arm, weight in VARIANCE_TRAP_UNCERTAINTY_WEIGHTS.items()
            ],
            plotters=[
                VarianceTrapPlotter(
                    name="variance-trap",
                    title="Mean error and variance ratio over training from a broad, wrong start",
                    scenario=solver.scenario,
                    uncertainty_weights=VARIANCE_TRAP_UNCERTAINTY_WEIGHTS,
                )
            ],
            sweep=[{"seed": seed} for seed in range(seeds)],
        )


sip_variance_trap_experiment = VarianceTrapExperiment()
