import math
from dataclasses import replace

import jax
import pytest

from cem.sip import (
    EnvironmentFeatures,
    MismatchSettings,
    PurificationSettings,
    SIPAgentSettings,
    TDSettings,
)

_SETTINGS = (MismatchSettings, TDSettings)
_DEFAULT_CAUSAL_WEIGHT = 2.0


@pytest.mark.parametrize("settings", _SETTINGS)
def test_default_witness_weights_are_one_each(settings: type[PurificationSettings]) -> None:
    default = settings()
    assert default.causal_weight == _DEFAULT_CAUSAL_WEIGHT
    assert default.damping_balance == 0.0
    assert default.integral_weight == 1.0


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("damping_balance", [-math.inf, -800.0, -1.0, 0.0, 1.0, 800.0, math.inf])
def test_integral_weight_is_the_logistic_share(
    settings: type[PurificationSettings], damping_balance: float
) -> None:
    integral_weight = settings(causal_weight=3.0, damping_balance=damping_balance).integral_weight
    assert integral_weight == pytest.approx(3.0 * float(jax.nn.sigmoid(-damping_balance)))


@pytest.mark.parametrize("settings", _SETTINGS)
def test_without_damping_keeps_the_integral_weight(settings: type[PurificationSettings]) -> None:
    original = settings(causal_weight=3.0, damping_balance=math.log(2.0))
    integral_only = original.without_damping()
    assert integral_only.damping_balance == -math.inf
    assert integral_only.integral_weight == pytest.approx(original.integral_weight)
    assert integral_only.integral_weight == pytest.approx(1.0)


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("causal_weight", [-0.5, math.inf, math.nan])
def test_causal_weight_rejects_negative_and_nonfinite(
    settings: type[PurificationSettings], causal_weight: float
) -> None:
    with pytest.raises(ValueError, match="causal_weight"):
        settings(causal_weight=causal_weight)


@pytest.mark.parametrize("settings", _SETTINGS)
def test_damping_balance_rejects_nan(settings: type[PurificationSettings]) -> None:
    with pytest.raises(ValueError, match="damping_balance"):
        settings(damping_balance=math.nan)


def test_uncertainty_weight_may_be_zero() -> None:
    assert TDSettings(uncertainty_weight=0.0).uncertainty_weight == 0.0
    assert TDSettings().uncertainty_weight == 1.0


@pytest.mark.parametrize("uncertainty_weight", [-0.5, math.inf, math.nan])
def test_uncertainty_weight_rejects_negative_and_nonfinite(uncertainty_weight: float) -> None:
    with pytest.raises(ValueError, match="uncertainty_weight"):
        TDSettings(uncertainty_weight=uncertainty_weight)


@pytest.mark.parametrize("name", ["curiosity_weight", "tracking_weight"])
@pytest.mark.parametrize("weight", [-0.5, math.inf, math.nan])
def test_drive_weights_reject_negative_and_nonfinite(name: str, weight: float) -> None:
    environment = EnvironmentFeatures(observation_features=1, action_features=1)
    with pytest.raises(ValueError, match=name):
        replace(SIPAgentSettings(environment=environment, level_sizes=()), **{name: weight})
