"""Experiments available from the command line, indexed by name."""

from cem.framework.plotter import Experiment
from cem.npn.experiments.supervised.calibration import supervised_calibration_experiment
from cem.npn.experiments.supervised.missingness import supervised_missingness_experiment
from cem.sip.experiments.causal_value import sip_causal_value_experiment
from cem.sip.experiments.emitter_credit import (
    sip_direct_credit_experiment,
    sip_inherited_credit_experiment,
    sip_inherited_credit_limits_experiment,
    sip_inherited_precision_experiment,
    sip_precision_credit_experiment,
    sip_shared_parameter_credit_experiment,
)
from cem.sip.experiments.instruments import (
    sip_exclusion_repair_experiment,
    sip_inherited_instrument_experiment,
    sip_instrument_depth_experiment,
)
from cem.sip.experiments.noise_generation import sip_noise_generation_experiment
from cem.sip.experiments.prediction import (
    sip_causal_mean_experiment,
    sip_causal_variance_experiment,
    sip_endogenous_gain_experiment,
    sip_nonlinear_effect_experiment,
    sip_witness_diagnostics_experiment,
)
from cem.sip.experiments.return_moments import sip_return_moments_experiment
from cem.sip.experiments.variance_trap import sip_variance_trap_experiment

experiments: dict[str, Experiment] = {
    experiment.name: experiment
    for experiment in [
        supervised_missingness_experiment,
        supervised_calibration_experiment,
        sip_inherited_instrument_experiment,
        sip_instrument_depth_experiment,
        sip_exclusion_repair_experiment,
        sip_causal_mean_experiment,
        sip_causal_variance_experiment,
        sip_witness_diagnostics_experiment,
        sip_nonlinear_effect_experiment,
        sip_endogenous_gain_experiment,
        sip_direct_credit_experiment,
        sip_inherited_credit_experiment,
        sip_inherited_credit_limits_experiment,
        sip_precision_credit_experiment,
        sip_shared_parameter_credit_experiment,
        sip_noise_generation_experiment,
        sip_inherited_precision_experiment,
        sip_return_moments_experiment,
        sip_causal_value_experiment,
        sip_variance_trap_experiment,
    ]
}
