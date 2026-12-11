import math
from dataclasses import replace

import pytest

from cem.sip import (
    EnvironmentFeatures,
    MismatchSettings,
    PurificationSettings,
    SIPAgentSettings,
    TDSettings,
)

_SETTINGS = (MismatchSettings, TDSettings)


@pytest.mark.parametrize("settings", _SETTINGS)
def test_default_damping_balance_is_neutral(settings: type[PurificationSettings]) -> None:
    assert settings().damping_balance == 0.0


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("damping_balance", [-5.0, 5.0, math.nan])
def test_damping_balance_rejects_values_outside_its_bounds(
    settings: type[PurificationSettings], damping_balance: float
) -> None:
    with pytest.raises(ValueError, match="damping_balance"):
        settings(damping_balance=damping_balance)


def test_uncertainty_weight_may_be_zero() -> None:
    assert TDSettings(uncertainty_weight=0.0).uncertainty_weight == 0.0
    assert TDSettings().uncertainty_weight == 1.0


@pytest.mark.parametrize("uncertainty_weight", [-0.5, 2e3, math.nan])
def test_uncertainty_weight_rejects_values_outside_its_bounds(uncertainty_weight: float) -> None:
    with pytest.raises(ValueError, match="uncertainty_weight"):
        TDSettings(uncertainty_weight=uncertainty_weight)


@pytest.mark.parametrize("name", ["curiosity_weight", "tracking_weight"])
@pytest.mark.parametrize("weight", [0.0, 2e3, math.nan])
def test_drive_weights_reject_values_outside_their_bounds(name: str, weight: float) -> None:
    environment = EnvironmentFeatures(observation_features=1, action_features=1)
    with pytest.raises(ValueError, match=name):
        replace(SIPAgentSettings(environment=environment, level_sizes=()), **{name: weight})


@pytest.mark.parametrize("discount", [-0.1, 1.1, math.nan])
def test_discount_rejects_values_outside_the_unit_interval(discount: float) -> None:
    environment = EnvironmentFeatures(observation_features=1, action_features=1)
    with pytest.raises(ValueError, match="discount"):
        replace(SIPAgentSettings(environment=environment, level_sizes=()), discount=discount)


@pytest.mark.parametrize("causal_gain", [0.0, -1.0, math.inf, math.nan])
def test_causal_gain_must_be_positive_and_finite(causal_gain: float) -> None:
    environment = EnvironmentFeatures(observation_features=1, action_features=1)
    with pytest.raises(ValueError, match="causal_gain"):
        replace(SIPAgentSettings(environment=environment, level_sizes=()), causal_gain=causal_gain)


@pytest.mark.parametrize("name", ["learning_rate", "meta_learning_rate"])
@pytest.mark.parametrize("rate", [0.0, -0.1, math.inf, math.nan])
def test_learning_rates_must_be_positive_and_finite(name: str, rate: float) -> None:
    environment = EnvironmentFeatures(observation_features=1, action_features=1)
    with pytest.raises(ValueError, match=name):
        replace(SIPAgentSettings(environment=environment, level_sizes=()), **{name: rate})
