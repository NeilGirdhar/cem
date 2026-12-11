"""Construction settings for a SIP agent and its circuits."""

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

    The causal weight scales the confounding objective, and the damping balance divides it between
    the integral and proportional objectives: the integral objective gets the causal weight times
    σ(-b) and the proportional objective the causal weight times σ(b), where b is the balance. So b
    is the log ratio of the proportional weight to the integral weight, and the two weights sum to
    the causal weight. Both are metaparameters, so each must start within its bounds. See
    `sip-prediction-purification` in the thesis.
    """

    prediction_hidden_features: int | tuple[int, ...] = ()
    integral_witness_hidden_features: int | tuple[int, ...] = ()
    proportional_witness_hidden_features: int | tuple[int, ...] = ()
    causal_weight: float = 2.0
    damping_balance: float = 0.0

    def __post_init__(self) -> None:
        _check_range("causal_weight", self.causal_weight, MINIMUM_WEIGHT, MAXIMUM_WEIGHT)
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
    """Environment and feature widths, circuit settings, discount, and drive weights for an agent.

    The discount defines the return that the reward critic predicts, so it is fixed by the task
    rather than learned. The curiosity and tracking weights scale each sensation's curiosity and
    tracking values where they enter the reward observation, relative to environment reward, whose
    weight is one. So each weight scales its drive's share of both the critic's prediction and the
    intention goal.
    """

    environment: EnvironmentFeatures
    level_sizes: tuple[int, ...]
    prospect_sizes: tuple[int, ...] | None = None
    mismatch_settings: MismatchSettings = field(default_factory=MismatchSettings)
    td_settings: TDSettings = field(default_factory=TDSettings)
    discount: float = 1.0
    curiosity_weight: float = 1.0
    tracking_weight: float = 1.0

    def __post_init__(self) -> None:
        _check_range("discount", self.discount, 0.0, 1.0)
        _check_range("curiosity_weight", self.curiosity_weight, MINIMUM_WEIGHT, MAXIMUM_WEIGHT)
        _check_range("tracking_weight", self.tracking_weight, MINIMUM_WEIGHT, MAXIMUM_WEIGHT)
