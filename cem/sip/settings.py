"""Construction settings for a SIP agent and its circuits."""

import math
from dataclasses import dataclass, field, replace
from typing import Self


@dataclass(frozen=True, kw_only=True)
class PurificationSettings:
    """Hidden-layer widths for a prediction map and its witnesses, and the witness weights.

    The causal weight scales the confounding objective, and the damping balance divides it between
    the integral and proportional objectives: the integral objective gets the causal weight times
    σ(-b) and the proportional objective the causal weight times σ(b), where b is the balance. So b
    is the log ratio of the proportional weight to the integral weight, and the two weights sum to
    the causal weight. A balance of -∞ leaves integral-only purification, and +∞ leaves
    proportional-only purification; the omitted witness still trains on its own loss. See
    `sip-prediction-purification` in the thesis.
    """

    prediction_hidden_features: int | tuple[int, ...] = ()
    integral_witness_hidden_features: int | tuple[int, ...] = ()
    proportional_witness_hidden_features: int | tuple[int, ...] = ()
    causal_weight: float = 2.0
    damping_balance: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.causal_weight) or self.causal_weight < 0:
            msg = "causal_weight must be finite and nonnegative"
            raise ValueError(msg)
        if math.isnan(self.damping_balance):
            msg = "damping_balance must not be NaN"
            raise ValueError(msg)

    @property
    def integral_weight(self) -> float:
        """The integral objective's weight, the causal weight times σ(-b)."""
        if self.damping_balance > 0:
            share = math.exp(-self.damping_balance)
            return self.causal_weight * share / (1.0 + share)
        return self.causal_weight / (1.0 + math.exp(self.damping_balance))

    def without_damping(self) -> Self:
        """Return these settings with the proportional objective removed.

        The integral objective keeps its weight, so the result differs from these settings only in
        the prediction's proportional push.
        """
        return replace(self, causal_weight=self.integral_weight, damping_balance=-math.inf)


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
    """Environment and feature widths, circuit settings, and drive weights for a SIP agent.

    The curiosity and tracking weights scale each sensation's curiosity and tracking values where
    they enter the reward observation, relative to environment reward, whose weight is one. So each
    weight scales its drive's share of both the critic's prediction and the intention goal.
    """

    environment: EnvironmentFeatures
    level_sizes: tuple[int, ...]
    prospect_sizes: tuple[int, ...] | None = None
    mismatch_settings: MismatchSettings = field(default_factory=MismatchSettings)
    td_settings: TDSettings = field(default_factory=TDSettings)
    curiosity_weight: float = 1.0
    tracking_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("curiosity_weight", "tracking_weight"):
            weight = getattr(self, name)
            if not math.isfinite(weight) or weight < 0:
                msg = f"{name} must be finite and nonnegative"
                raise ValueError(msg)
