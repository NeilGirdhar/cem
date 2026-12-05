import math

import pytest

from cem.sip import MismatchSettings, PurificationSettings, TDSettings

_SETTINGS = (MismatchSettings, TDSettings)


@pytest.mark.parametrize("settings", _SETTINGS)
def test_damping_weight_may_be_zero(settings: type[PurificationSettings]) -> None:
    assert settings(damping_weight=0.0).damping_weight == 0.0
    assert settings().damping_weight == 1.0


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("damping_weight", [-0.5, math.inf, math.nan])
def test_damping_weight_rejects_negative_and_nonfinite(
    settings: type[PurificationSettings], damping_weight: float
) -> None:
    with pytest.raises(ValueError, match="damping_weight"):
        settings(damping_weight=damping_weight)


def test_uncertainty_weight_may_be_zero() -> None:
    assert TDSettings(uncertainty_weight=0.0).uncertainty_weight == 0.0
    assert TDSettings().uncertainty_weight == 1.0


@pytest.mark.parametrize("uncertainty_weight", [-0.5, math.inf, math.nan])
def test_uncertainty_weight_rejects_negative_and_nonfinite(uncertainty_weight: float) -> None:
    with pytest.raises(ValueError, match="uncertainty_weight"):
        TDSettings(uncertainty_weight=uncertainty_weight)
