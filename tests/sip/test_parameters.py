import math

import jax
import jax.numpy as jnp
import pytest

from cem.framework.graph import DisGradientTransformation, DisModel, Model
from cem.sip.experiments.prediction import sgd_gradient_transformations
from cem.sip.model import adam_gradient_transformations
from cem.sip.parameters import (
    MAXIMUM_BALANCE,
    MAXIMUM_WEIGHT,
    LogWeightParameter,
    MetaParameter,
    balance_parameter,
    log_weight_parameter,
    multiplier_parameter,
)

_LEARNING_RATE = 0.1
_META_LEARNING_RATE = 0.01


class _MetaModel(Model):
    multiplier: MetaParameter
    balance: MetaParameter
    log_weight: LogWeightParameter


def test_setting_stops_the_circuit_gradient() -> None:
    """The circuit's losses never train a metaparameter."""
    gradient = jax.grad(lambda value: jnp.square(MetaParameter(value).setting))(jnp.asarray(2.0))
    assert gradient == 0.0


def test_log_weight_reads_as_its_weight() -> None:
    parameter = log_weight_parameter(2.5)
    assert parameter.value == pytest.approx(math.log(2.5))
    assert parameter.weight == pytest.approx(2.5)


@pytest.mark.parametrize(
    "transform",
    [
        adam_gradient_transformations(_LEARNING_RATE, _META_LEARNING_RATE),
        sgd_gradient_transformations(_LEARNING_RATE, _META_LEARNING_RATE),
    ],
)
def test_metaparameters_take_sgd_within_their_bounds(
    transform: DisGradientTransformation,
) -> None:
    """Each step is SGD at the meta learning rate, projected into the metaparameter's bounds."""
    parameter_types = tuple(transform.learnable_parameter_types())
    model = _MetaModel(
        multiplier_parameter(0.005),
        balance_parameter(MAXIMUM_BALANCE - 0.005),
        log_weight_parameter(1.0),
    )
    gradient = _MetaModel(
        MetaParameter(jnp.asarray(1.0)),
        MetaParameter(jnp.asarray(-1.0)),
        LogWeightParameter(jnp.asarray(1.0)),
    )
    dis_model = DisModel.create(model, parameter_types)
    delta, _ = transform.update(
        DisModel.create(gradient, parameter_types), transform.init(dis_model), dis_model
    )
    update = delta.assembled()
    assert isinstance(update, _MetaModel)
    # Each unprojected step is 0.01, so both bounds clip it at 0.005.
    assert update.multiplier.value == pytest.approx(-0.005)
    assert update.balance.value == pytest.approx(0.005)
    assert update.log_weight.value == pytest.approx(-_META_LEARNING_RATE)


def test_bounds_hold_the_largest_weights() -> None:
    assert multiplier_parameter(MAXIMUM_WEIGHT).upper == MAXIMUM_WEIGHT
    assert math.exp(log_weight_parameter(MAXIMUM_WEIGHT).upper) == pytest.approx(MAXIMUM_WEIGHT)
