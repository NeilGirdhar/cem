"""Construction settings for a SIP agent and its circuits."""

import math
from dataclasses import dataclass, field

from cem.sip.parameters import MAXIMUM_BALANCE, MAXIMUM_WEIGHT, MINIMUM_WEIGHT


def _check_range(name: str, value: float, lower: float, upper: float) -> None:
    """Reject a metaparameter's initial value outside its bounds, including NaN."""
    if not lower <= value <= upper:
        msg = f"{name} must lie in [{lower}, {upper}]"
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class PurificationSettings:
    """Hidden-layer widths for a prediction map and its witnesses, and the witness weights.

    The damping balance b divides the confounding objective between the integral and proportional
    objectives: for causal gain g (see `SIPAgentSettings`), the integral objective gets weight
    g exp(-b / 2) and the proportional objective g exp(b / 2). So b is the log ratio of the
    proportional weight to the integral weight, and the gain is the two weights' geometric mean.
    The balance is a metaparameter, so it must start within its bounds. See
    `sip-prediction-purification` in the thesis.
    """

    prediction_hidden_features: int | tuple[int, ...] = ()
    integral_witness_hidden_features: int | tuple[int, ...] = ()
    proportional_witness_hidden_features: int | tuple[int, ...] = ()
    damping_balance: float = 0.0

    def __post_init__(self) -> None:
        _check_range("damping_balance", self.damping_balance, -MAXIMUM_BALANCE, MAXIMUM_BALANCE)


@dataclass(frozen=True, kw_only=True)
class MismatchSettings(PurificationSettings):
    """Purification settings for a mismatch circuit."""


@dataclass(frozen=True, kw_only=True)
class TDSettings(PurificationSettings):
    """Purification settings for the TD-error circuit, and its uncertainty weight.

    The uncertainty weight scales the uncertainty loss in the prediction's update. A weight of zero
    removes it, which leaves the reconstruction loss to calibrate the predicted variance. The weight
    starts at this value and learns from the calibration of the predicted variance (see `TDError`),
    unless it is fixed. See `sip-td-uncertainty` in the thesis.
    """

    uncertainty_weight: float = 1.0
    fixed_uncertainty_weight: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_range("uncertainty_weight", self.uncertainty_weight, 0.0, MAXIMUM_WEIGHT)


@dataclass(frozen=True, kw_only=True)
class EnvironmentFeatures:
    """Widths of the observation, action, and reward at the environment boundary."""

    observation_features: int
    action_features: int
    reward_features: int = 1


@dataclass(frozen=True, kw_only=True)
class SIPAgentSettings:
    """Environment and feature widths, circuit settings, learning rates, and the agent's weights.

    The learning rate sets the step size of every learned parameter except the metaparameters,
    which take SGD at the meta learning rate. Metaparameter meta-losses are of order one, so the
    meta learning rate is set for a metaparameter to settle within a few thousand updates; at 0.01
    the uncertainty weight frees experiment 16's broad prediction and then decays to zero.

    The discount defines the return that the reward critic predicts, so it is fixed by the task
    rather than learned.

    The causal gain is how strongly every circuit's prediction responds to the confounding its
    witnesses detect: each witness objective's weight at a neutral damping balance. Any positive
    gain drives the prediction to the same causal answer, since the integral witness accumulates
    until the instrument-predictable residual is gone, so the gain sets only how fast it gets
    there. Like a learning rate, too small a gain leaves purification unfinished within a training
    budget, and too large a gain makes the correction overshoot and oscillate. At one, a unit of
    detected confounding pushes the prediction as hard as a unit of reconstruction error.

    The curiosity and tracking weights scale each sensation's curiosity and tracking values where
    they enter the reward observation, relative to environment reward, whose weight is one. So each
    weight scales its drive's share of both the critic's prediction and the intention goal.
    """

    environment: EnvironmentFeatures
    level_sizes: tuple[int, ...]
    prospect_sizes: tuple[int, ...] | None = None
    mismatch_settings: MismatchSettings = field(default_factory=MismatchSettings)
    td_settings: TDSettings = field(default_factory=TDSettings)
    learning_rate: float = 0.003
    meta_learning_rate: float = 0.01
    discount: float = 1.0
    causal_gain: float = 1.0
    curiosity_weight: float = 1.0
    tracking_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("learning_rate", "meta_learning_rate"):
            if not 0.0 < getattr(self, name) < math.inf:
                msg = f"{name} must be positive and finite"
                raise ValueError(msg)
        _check_range("discount", self.discount, 0.0, 1.0)
        if not 0.0 < self.causal_gain < math.inf:
            msg = "causal_gain must be positive and finite"
            raise ValueError(msg)
        _check_range("curiosity_weight", self.curiosity_weight, MINIMUM_WEIGHT, MAXIMUM_WEIGHT)
        _check_range("tracking_weight", self.tracking_weight, MINIMUM_WEIGHT, MAXIMUM_WEIGHT)
