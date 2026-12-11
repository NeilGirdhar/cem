"""Check test 16: the uncertainty loss frees a broad, wrong value prediction."""

import pytest

from cem.commands.registry import experiments
from cem.sip.experiments.return_moments import (
    ADAPTIVE_UNCERTAINTY_WEIGHT,
    WITH_UNCERTAINTY_LOSS,
    WITHOUT_UNCERTAINTY_LOSS,
)
from cem.sip.experiments.variance_trap import VarianceTrapExperiment, sip_variance_trap_experiment

_SEEDS = 2
# Without the uncertainty loss, the variance stays about 83 times the return variance, and every
# state's late mean keeps the initial offset's sign, by at least 0.13, in every seed of five.
_TRAPPED_RATIO = 50.0
_TRAPPED_BIAS = 0.05
# With it, the mean error stays below the escape threshold from about update 1075 on, every late
# bias is at most 0.053, and the variance lies within 4.3% of the fixed point, in every seed of
# five.
_ESCAPE_BY = 1500
_UNBIASED = 0.1
_FIXED_POINT = 0.1
# With an adaptive weight, the prediction escapes from about update 604 to 631, the late weight is
# about 0.0008, and the late variance lies within 0.4% of the return variance, in every seed of
# five.
_ADAPTIVE_ESCAPE_BY = 800
_VANISHED = 0.01
_CALIBRATED = 0.05


def test_variance_trap_experiment_is_registered() -> None:
    assert experiments["sip-variance-trap"] is sip_variance_trap_experiment


@pytest.mark.usefixtures("log")
def test_uncertainty_loss_escapes_the_variance_trap() -> None:
    """The uncertainty loss lets a broad, wrong prediction become calibrated and unbiased.

    Without it, the prediction stays broad, so its mean learns slowly and keeps the sign of its
    initial error. With it, the variance falls to its fixed point, and the mean follows to the
    return mean without bias. An adaptive weight escapes sooner and then falls to zero, leaving the
    variance calibrated.
    """
    experiment = VarianceTrapExperiment(seeds=_SEEDS)
    (plotter,) = experiment.plotters
    series = plotter.plotted_series(experiment.runs({}))
    scores = series["seed scores"]
    for score in scores[WITHOUT_UNCERTAINTY_LOSS]:
        assert score["escape_update"] is None
        assert score["late_variance_ratio"] > _TRAPPED_RATIO
        assert all(bias > _TRAPPED_BIAS for bias in score["late_bias"])
    for score in scores[WITH_UNCERTAINTY_LOSS]:
        assert score["escape_update"] is not None
        assert score["escape_update"] < _ESCAPE_BY
        assert all(abs(bias) < _UNBIASED for bias in score["late_bias"])
        assert abs(score["late_fixed_point_ratio"] - 1.0) < _FIXED_POINT
    for score in scores[ADAPTIVE_UNCERTAINTY_WEIGHT]:
        assert score["escape_update"] is not None
        assert score["escape_update"] < _ADAPTIVE_ESCAPE_BY
        assert all(abs(bias) < _UNBIASED for bias in score["late_bias"])
        assert abs(score["late_variance_ratio"] - 1.0) < _CALIBRATED
        assert score["late_uncertainty_weight"] < _VANISHED
