"""Construction settings for a SIP agent and its circuits."""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True, kw_only=True)
class PurificationSettings:
    """Hidden-layer widths for a prediction map and its witnesses, and the proportional weight.

    The damping weight scales the proportional objective within the confounding objective. A
    damping weight of zero removes the proportional loss from the prediction's update, which leaves
    integral-only purification. The proportional witness still trains on its own loss. See
    `sip-prediction-purification` in the thesis.
    """

    prediction_hidden_features: int | tuple[int, ...] = ()
    integral_witness_hidden_features: int | tuple[int, ...] = ()
    proportional_witness_hidden_features: int | tuple[int, ...] = ()
    damping_weight: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.damping_weight) or self.damping_weight < 0:
            msg = "damping_weight must be finite and nonnegative"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class MismatchSettings(PurificationSettings):
    """Purification settings for a mismatch circuit."""


@dataclass(frozen=True, kw_only=True)
class TDSettings(PurificationSettings):
    """Purification settings for the TD-error circuit, its discount, and its uncertainty weight.

    The uncertainty weight scales the uncertainty loss in the prediction's update. A weight of zero
    removes it, which leaves the reconstruction loss to calibrate the predicted variance. See
    `sip-td-uncertainty` in the thesis.
    """

    discount: float = 1.0
    uncertainty_weight: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.uncertainty_weight) or self.uncertainty_weight < 0:
            msg = "uncertainty_weight must be finite and nonnegative"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class EnvironmentFeatures:
    """Widths of the observation, action, and reward at the environment boundary."""

    observation_features: int
    action_features: int
    reward_features: int = 1


@dataclass(frozen=True, kw_only=True)
class SIPAgentSettings:
    """Environment widths, internal feature widths, and circuit settings for a SIP agent."""

    environment: EnvironmentFeatures
    level_sizes: tuple[int, ...]
    prospect_sizes: tuple[int, ...] | None = None
    mismatch_settings: MismatchSettings = field(default_factory=MismatchSettings)
    td_settings: TDSettings = field(default_factory=TDSettings)
